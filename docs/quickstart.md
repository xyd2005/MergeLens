# 本地运行 MergeLens

准备好 Python、Node.js 和 Docker。从仓库根目录复制配置文件，在 `.env` 中填写模型配置。访问私有 GitHub 仓库时还需配置 `GITHUB_TOKEN`。

```bash
cp .env.example .env
docker compose up -d postgres etcd minio milvus
```

在 macOS 或 Linux 上启动后端。

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-local-embedding.txt
python -m uvicorn app.main:app --reload
```

Windows PowerShell 下可用 `py -m venv .venv` 创建环境，再用 `.\.venv\Scripts\Activate.ps1` 激活。默认使用本地 Qwen 向量模型，首次使用时需要下载模型。

另开终端，从仓库根目录启动前端。

```bash
cd frontend
npm ci
npm run dev
```

前端默认地址为 [localhost:3000](http://localhost:3000)，后端接口文档位于 [localhost:8000/docs](http://localhost:8000/docs)。
