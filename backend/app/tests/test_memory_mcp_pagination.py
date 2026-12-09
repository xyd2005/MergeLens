import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes.chat import _build_conversation_tools
from app.core.config import settings
from app.db.models import ChatSession, Conversation, RecallEvent, Repository
from app.db.session import Base
from app.services.agents.chat_agent import ChatAgent
from app.services.mcp_client import StdioMcpClient


TOOL = "devflow_read_session_events"
TAIL_MARKER = "SEALED-TAIL-7496"


@pytest.fixture
def sealed_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'memory.db').as_posix()}"
    monkeypatch.setattr(settings, "database_url", database_url)
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as db:
            repo = Repository(owner="test", name="memory", full_name="test/memory")
            db.add(repo)
            db.flush()
            conversation = Conversation(repo_id=repo.id, title="Pagination fixture")
            db.add(conversation)
            db.flush()
            session = ChatSession(
                repo_id=repo.id,
                conversation_id=conversation.id,
                digest="甲乙丙丁" * 2100,
                transcript_json={"agent_events": [{"type": "tool_result", "content": TAIL_MARKER}]},
            )
            db.add(session)
            db.commit()
            yield db, repo, conversation, session
    finally:
        engine.dispose()


def _next_offset(result: str) -> int:
    cursor = re.search(r"\bnext_offset=(\d+)", result)
    assert cursor is not None
    return int(cursor[1])


@pytest.mark.asyncio
async def test_stdio_mcp_session_pages_reassemble_original(sealed_session) -> None:
    _, repo, conversation, session = sealed_session
    client = StdioMcpClient()
    tool = next(tool for tool in (await client.inspect_server())["tools"] if tool["name"] == TOOL)
    schema = tool["inputSchema"]
    assert schema["properties"]["offset"]["type"] == "integer"
    assert schema["properties"]["offset"]["minimum"] == 0
    assert "offset" not in schema["required"]

    arguments = {
        "repo_id": str(repo.id),
        "conversation_id": str(conversation.id),
        "session_id": str(session.id),
        "include_transcript": False,
    }
    first_result = await client.call_tool(TOOL, arguments)
    first = first_result["content"][0]["text"]
    cursor = _next_offset(first)
    assert cursor == 8000
    assert first_result["_meta"]["devflow_session_continuation"] == {
        "session_id": str(session.id), "next_offset": cursor, "include_transcript": False,
    }
    second_result = await client.call_tool(TOOL, {**arguments, "offset": cursor})
    second = second_result["content"][0]["text"]
    assert first.split("\n\n")[-1] + second.split("\n\n")[-1] == session.digest
    assert "next_offset" not in second
    assert "_meta" not in second_result
    assert TAIL_MARKER not in second


@pytest.mark.asyncio
@pytest.mark.parametrize("required_prefetch", [True, False])
async def test_chat_agent_passes_visible_cursor_to_real_mcp(sealed_session, required_prefetch: bool) -> None:
    db, repo, conversation, session = sealed_session
    session_id = str(session.id)

    class CursorFollowingModel:
        def bind_tools(self, tools: list[Any]):
            tool = next(tool for tool in tools if tool.name == TOOL)
            assert "offset" in tool.args
            assert "next_offset" in tool.description
            return self

        async def ainvoke(self, messages: list[Any]) -> AIMessage:
            context = "\n".join(str(message.content) for message in messages)
            arguments = {"session_id": session_id, "include_transcript": True}
            if TAIL_MARKER in context:
                return AIMessage(content=f"Read back {TAIL_MARKER}")
            cursor = re.search(r"\bnext_offset=(\d+)", context)
            if cursor:
                arguments["offset"] = int(cursor[1])
            return AIMessage(
                content="",
                tool_calls=[{"name": TOOL, "args": arguments, "id": f"page-{arguments.get('offset', 0)}"}],
            )

    result = await ChatAgent(model=CursorFollowingModel()).run(
        {"message": f"请核对封存记录 {session_id} 中的工具结果。" + (f" 使用 {TOOL}。" if required_prefetch else "")},
        {
            "repo_id": str(repo.id),
            "conversation_id": str(conversation.id),
            "tools": _build_conversation_tools(repo, conversation, db),
        },
    )
    assert TAIL_MARKER in result["answer"], result["completion"]
    assert [(call["status"], call["arguments"].get("offset", 0)) for call in result["tool_calls"]] == [
        ("success", 0),
        ("success", 8000),
    ]
    events = db.query(RecallEvent).filter(RecallEvent.tool_name == TOOL).all()
    assert sorted(event.meta["offset"] for event in events) == [0, 8000]
