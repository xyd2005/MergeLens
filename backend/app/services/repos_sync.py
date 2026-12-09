# 仓库同步分成三步：按仓库加锁、拉取 GitHub 数据、把快照写入数据库。
# 等远端响应时，数据库还没有开启写入快照的事务。
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TypeVar
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException
from sqlalchemy import delete, or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import MultipleResultsFound
from sqlalchemy.orm import InstrumentedAttribute, Session

from app.core.config import settings
from app.core.security import decrypt_token
from app.db.concurrency import run_blocking
from app.db.models import Issue, PRFile, PRReviewComment, PullRequest, Repository, WorkflowRun
from app.schemas.repos import RepoSyncRequest, RepoSyncResponse
from app.services.github.actions import get_workflow_run_logs, list_workflow_run_jobs, list_workflow_runs
from app.services.github.issues import list_issues
from app.services.github.pull_requests import list_pull_request_files, list_pull_request_review_comments, list_pull_requests
from app.services.repo_sync_guard import repository_sync_guard


# 每批最多处理 250 条主记录，控制 IN 查询的参数数量和 ORM 写入规模。
# 同步请求的 limit 负责限制上游拉取数量，这里负责决定落库时怎么分批。
# 本地 PostgreSQL 的 5,000 条 CI 落库对照中，250 在首次写入和重复同步里都接近最快的一档。
SYNC_BATCH_SIZE = 250
SnapshotItem = TypeVar("SnapshotItem")
SyncedRow = TypeVar("SyncedRow", Issue, PullRequest, WorkflowRun)


def parse_github_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def login_of(user: dict | None) -> str | None:
    return user.get("login") if user else None


# 远端主记录与明细先存在内存。None 表示明细拉取失败，空列表表示成功返回且没有明细。
@dataclass
class SyncSnapshot:
    issues: list[dict] = field(default_factory=list)
    pull_requests: list[tuple[dict, list[dict] | None, list[dict] | None]] = field(default_factory=list)
    workflow_runs: list[tuple[dict, list[dict] | None, str | None]] = field(default_factory=list)


# 在短会话中读取仓库连接信息，再把脱离 Session 的对象交给网络阶段。
def _load_repository(engine: Engine, repo_id: UUID) -> Repository:
    with Session(engine) as reader:
        repo = reader.get(Repository, repo_id)
        if repo is None:
            raise HTTPException(status_code=404, detail="未找到仓库")
        reader.expunge(repo)
        return repo


# 手动、定时和脚本入口共用同一把仓库锁。PostgreSQL 的会话级锁同时排除其他后端进程。
# 提交调用方已有的变更后才发起远端请求，落库阶段在工作线程内使用独立 Session。
async def sync_repository(db: Session, repo: Repository, payload: RepoSyncRequest) -> RepoSyncResponse:
    engine, repo_id = db.get_bind(), repo.id
    async with repository_sync_guard(engine, repo_id):
        await run_blocking(db.commit)
        target = await run_blocking(_load_repository, engine, repo_id)
        snapshot, result = await _fetch_snapshot(target, payload)
        await run_blocking(_persist_snapshot, engine, repo_id, snapshot, result, payload.limit)
        db.expire_all()
        return result


# 此阶段调用 GitHub API 并记录分页覆盖范围和各数据源的失败情况。
async def _fetch_snapshot(repo: Repository, payload: RepoSyncRequest) -> tuple[SyncSnapshot, RepoSyncResponse]:
    if repo.provider not in {"github", "github_compatible"}:
        raise HTTPException(status_code=400, detail=f"{repo.provider} sync is not implemented yet")

    synced = {"issues": 0, "pull_requests": 0, "workflow_runs": 0}
    token = decrypt_token(repo.github_token_encrypted, settings.token_encryption_key) if repo.github_token_encrypted else None
    base_url = repo.api_base_url
    sources = {key: {"status": "skipped", "count": 0, "complete": False, "pages": 0} for key in synced}
    errors: list[str] = []
    snapshot = SyncSnapshot()

    # 主列表请求失败记为 failed，单条明细请求失败记为 partial。
    async def fetch(source: str, loader, *args, detail: str | None = None, **kwargs):
        try:
            items = await loader(*args, **kwargs)
        except (httpx.HTTPError, ValueError) as exc:
            reason = f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            message = f"{source}{'/' + detail if detail else ''}: {reason}"
            errors.append(message)
            sources[source]["status"] = "partial" if detail else "failed"
            sources[source]["complete"] = False
            return None
        if detail is None:
            complete = getattr(items, "complete", True)
            sources[source] = {
                "status": ("completed" if items else "empty") if complete else "partial",
                "count": len(items), "complete": complete, "pages": getattr(items, "pages", 1),
            }
        return items

    if payload.sync_issues:
        remote_issues = await fetch("issues", list_issues, repo.owner, repo.name, token=token, limit=payload.limit, base_url=base_url)
        snapshot.issues = list(remote_issues or [])
        synced["issues"] = len(snapshot.issues)

    if payload.sync_pull_requests:
        remote_prs = await fetch("pull_requests", list_pull_requests, repo.owner, repo.name, token=token, limit=payload.limit, base_url=base_url)
        for item in remote_prs or []:
            number = item.get("number", 0)
            files = await fetch("pull_requests", list_pull_request_files, repo.owner, repo.name, number, token=token, base_url=base_url, detail=f"#{number}/files")
            comments = await fetch("pull_requests", list_pull_request_review_comments, repo.owner, repo.name, number, token=token, base_url=base_url, detail=f"#{number}/comments")
            snapshot.pull_requests.append((item, files, comments))
        synced["pull_requests"] = len(snapshot.pull_requests)

    if payload.sync_workflow_runs:
        remote_runs = await fetch("workflow_runs", list_workflow_runs, repo.owner, repo.name, token=token, limit=payload.limit, base_url=base_url)
        for item in remote_runs or []:
            run_id = item.get("id")
            jobs = logs = None
            if run_id:
                jobs = await fetch("workflow_runs", list_workflow_run_jobs, repo.owner, repo.name, run_id, token=token, base_url=base_url, detail=f"{run_id}/jobs")
                if item.get("conclusion") == "failure":
                    logs = await fetch("workflow_runs", get_workflow_run_logs, repo.owner, repo.name, run_id, token=token, base_url=base_url, detail=f"{run_id}/logs")
            snapshot.workflow_runs.append((item, jobs, logs))
        synced["workflow_runs"] = len(snapshot.workflow_runs)

    requested = [item for item in sources.values() if item["status"] != "skipped"]
    if not requested:
        status = "skipped"
    elif all(item["status"] == "failed" for item in requested):
        status = "failed"
    elif any(item["status"] in {"failed", "partial"} for item in requested):
        status = "partial"
    else:
        status = "completed" if any(synced.values()) else "empty"
    messages = {
        "completed": "已完成所选数据源的全部分页同步。",
        "empty": "所选数据源请求成功，但未返回记录；不能据此判断仓库健康。",
        "partial": "同步不完整：存在请求失败或数量上限，请查看各数据源状态。",
        "failed": "同步失败，未获取到有效的新数据；保留已有数据。",
        "skipped": "未选择数据源，没有执行同步。",
    }
    return snapshot, RepoSyncResponse(repo_id=repo.id, status=status, synced=synced, sources=sources, errors=errors, message=messages[status])


def _batches(items: list[SnapshotItem]) -> Iterator[list[SnapshotItem]]:
    for start in range(0, len(items), SYNC_BATCH_SIZE):
        yield items[start : start + SYNC_BATCH_SIZE]


def _remote_id(item: dict) -> int | None:
    # 兼容返回字符串 ID 的服务，使查询参数与数据库里的整数键一致。
    value = item.get("id")
    return int(value) if value is not None else None


def _existing_rows(
    db: Session,
    model: type[SyncedRow],
    remote_key: InstrumentedAttribute[int | None],
    repo_id: UUID,
    items: Iterable[dict],
) -> dict[int | None, SyncedRow]:
    # 一个批次只查本仓库和本批 GitHub ID 对应的行。结果按 ID 存入字典，循环中直接查字典。
    remote_ids = {_remote_id(item) for item in items}
    matches = remote_key.in_(remote_ids - {None})
    if None in remote_ids:
        # 缺少远端 ID 时沿用原先对空键的匹配方式，SQL 需要显式使用 IS NULL。
        matches = or_(matches, remote_key.is_(None))
    rows: dict[int | None, SyncedRow] = {}
    for row in db.scalars(select(model).where(model.repo_id == repo_id, matches)):
        key = getattr(row, remote_key.key)
        if key in rows:
            # 和原来的 one_or_none() 一样，遇到本地重复键时抛异常，让事务回滚。
            raise MultipleResultsFound(f"Duplicate {model.__tablename__} key for repository {repo_id}: {key}")
        rows[key] = row
    return rows


def _persist_issues(db: Session, repo_id: UUID, batch: list[dict]) -> None:
    existing = _existing_rows(db, Issue, Issue.github_issue_id, repo_id, batch)
    for item in batch:
        remote_id = _remote_id(item)
        issue = existing.get(remote_id)
        if issue is None:
            issue = Issue(repo_id=repo_id, github_issue_id=remote_id, number=0, title="")
            db.add(issue)
            # 先登记新对象。同一批遇到相同 ID 时，后来的记录会更新这个对象。
            existing[remote_id] = issue
        issue.number = item.get("number", issue.number)
        issue.title = item.get("title") or issue.title
        issue.body = item.get("body")
        issue.state = item.get("state") or "open"
        issue.labels = [label.get("name") for label in item.get("labels", []) if label.get("name")]
        issue.author = login_of(item.get("user"))
        issue.assignees = [login_of(user) for user in item.get("assignees", []) if login_of(user)]
        issue.created_at = parse_github_datetime(item.get("created_at"))
        issue.updated_at = parse_github_datetime(item.get("updated_at"))
        issue.closed_at = parse_github_datetime(item.get("closed_at"))


def _persist_pull_requests(
    db: Session,
    repo_id: UUID,
    batch: list[tuple[dict, list[dict] | None, list[dict] | None]],
) -> None:
    existing = _existing_rows(db, PullRequest, PullRequest.github_pr_id, repo_id, (item for item, _, _ in batch))
    files_by_pr: dict[UUID, list[dict]] = {}
    comments_by_pr: dict[UUID, list[dict]] = {}
    for item, files, review_comments in batch:
        remote_id = _remote_id(item)
        pr = existing.get(remote_id)
        if pr is None:
            # 在应用层生成本地 UUID，收集文件和评论时就能引用它，无需为每个新 PR 单独 flush。
            pr = PullRequest(id=uuid4(), repo_id=repo_id, github_pr_id=remote_id, number=0, title="")
            db.add(pr)
            existing[remote_id] = pr
        pr.number = item.get("number", pr.number)
        pr.title = item.get("title") or pr.title
        pr.body = item.get("body")
        pr.state = item.get("state") or "open"
        pr.author = login_of(item.get("user"))
        pr.base_branch = (item.get("base") or {}).get("ref")
        pr.head_branch = (item.get("head") or {}).get("ref")
        pr.merged_at = parse_github_datetime(item.get("merged_at"))
        pr.created_at = parse_github_datetime(item.get("created_at"))
        pr.updated_at = parse_github_datetime(item.get("updated_at"))

        # None means the request failed. An empty list is a successful replacement.
        if files is not None:
            files_by_pr[pr.id] = files
        if review_comments is not None:
            comments_by_pr[pr.id] = review_comments

    # 先让整批 PR 主记录入库，再按成功返回的 PR ID 批量替换对应的两类明细。
    db.flush()
    if files_by_pr:
        db.execute(delete(PRFile).where(PRFile.pr_id.in_(files_by_pr)), execution_options={"synchronize_session": False})
        db.add_all(
            PRFile(
                pr_id=pr_id,
                filename=item.get("filename") or "",
                status=item.get("status") or "modified",
                additions=item.get("additions") or 0,
                deletions=item.get("deletions") or 0,
                patch=item.get("patch"),
            )
            for pr_id, items in files_by_pr.items()
            for item in items
        )
    if comments_by_pr:
        db.execute(
            delete(PRReviewComment).where(PRReviewComment.pr_id.in_(comments_by_pr)),
            execution_options={"synchronize_session": False},
        )
        db.add_all(
            PRReviewComment(
                pr_id=pr_id,
                github_comment_id=item.get("id"),
                body=item.get("body"),
                path=item.get("path"),
                line=item.get("line") or item.get("original_line"),
                author=login_of(item.get("user")),
                created_at=parse_github_datetime(item.get("created_at")),
                updated_at=parse_github_datetime(item.get("updated_at")),
            )
            for pr_id, items in comments_by_pr.items()
            for item in items
        )


def _persist_workflow_runs(
    db: Session,
    repo_id: UUID,
    batch: list[tuple[dict, list[dict] | None, str | None]],
) -> None:
    existing = _existing_rows(db, WorkflowRun, WorkflowRun.github_run_id, repo_id, (item for item, _, _ in batch))
    for item, jobs, logs in batch:
        remote_id = _remote_id(item)
        run = existing.get(remote_id)
        if run is None:
            run = WorkflowRun(repo_id=repo_id, github_run_id=remote_id, name="workflow")
            db.add(run)
            existing[remote_id] = run
        run.name = item.get("name") or run.name
        run.status = item.get("status") or "unknown"
        run.conclusion = item.get("conclusion")
        run.html_url = item.get("html_url")
        run.created_at = parse_github_datetime(item.get("created_at"))
        run.updated_at = parse_github_datetime(item.get("updated_at"))
        # jobs 或失败日志请求未成功时，保留此前保存的明细。
        if remote_id and jobs is not None:
            run.jobs = [
                {
                    "id": job.get("id"),
                    "name": job.get("name"),
                    "status": job.get("status"),
                    "conclusion": job.get("conclusion"),
                    "html_url": job.get("html_url"),
                    "started_at": job.get("started_at"),
                    "completed_at": job.get("completed_at"),
                    "steps": [
                        {
                            "name": step.get("name"),
                            "status": step.get("status"),
                            "conclusion": step.get("conclusion"),
                            "number": step.get("number"),
                        }
                        for step in job.get("steps", [])
                    ],
                }
                for job in jobs
            ]
        if remote_id and run.conclusion == "failure" and logs is not None:
            run.logs_text = logs


# 所有远端请求完成后才开始写入快照。同一事务覆盖主记录、明细和同步状态，失败时整体回滚。
def _persist_snapshot(engine: Engine, repo_id: UUID, snapshot: SyncSnapshot, result: RepoSyncResponse, limit: int | None) -> None:
    # The repository sync lock covers this transaction and the preceding network reads.
    # 关闭查询前的自动 flush，改为显式按批发送写入。flush 不提交事务，下一批可以读到本次已写入的行。
    with Session(engine, autoflush=False) as db, db.begin():
        if engine.dialect.name == "postgresql":
            # 对单条数据库语句和锁等待设置超时，避免同步写入长时间等待。
            db.execute(text("SET LOCAL lock_timeout = '5s'"))
            db.execute(text("SET LOCAL statement_timeout = '30s'"))
        repo = db.get(Repository, repo_id)
        if repo is None:
            raise HTTPException(status_code=404, detail="未找到仓库")
        for batch in _batches(snapshot.issues):
            _persist_issues(db, repo_id, batch)
            db.flush()
        for batch in _batches(snapshot.pull_requests):
            _persist_pull_requests(db, repo_id, batch)
            db.flush()
        for batch in _batches(snapshot.workflow_runs):
            _persist_workflow_runs(db, repo_id, batch)
            db.flush()

        now = datetime.now(timezone.utc)
        if result.status in {"completed", "empty"}:
            repo.last_sync_at = now
        repo.sync_metadata = {**result.model_dump(mode="json"), "attempted_at": now.isoformat(), "limit": limit}


# 定时任务和脚本入口各自创建 Session，结束时关闭连接。
async def sync_repository_by_id(repo_id: UUID, payload: RepoSyncRequest) -> RepoSyncResponse | None:
    from app.db.session import SessionLocal

    db = SessionLocal()
    try:
        repo = await run_blocking(db.get, Repository, repo_id)
        if repo is None:
            return None
        return await sync_repository(db, repo, payload)
    finally:
        await run_blocking(db.close)
