# QQ Runtime 正式版 `.env` 配置说明

本说明对应启动文件：
- `client/qq_runtime.py`

该版本会优先读取项目根目录 `.env`，并支持你在 shell 里临时覆盖同名环境变量。

## 1. 安装与前置条件

1. 安装 QQ SDK（你已经装过可跳过）：

```bash
pip install qq-botpy
```

2. 确保依赖可用：
- `raganything`
- `lightrag`
- `openai`（当 `AGENT_PROVIDER=openai`）
- `anthropic`（当 `AGENT_PROVIDER=anthropic`）

## 2. 在项目根目录创建 `.env`

路径示例：
- `.env`（即 `/home/lh/project2026/ppt-RAG/.env`）

示例内容：

```dotenv
# -------------------- QQ channel --------------------
QQ_ENABLED=true
QQ_APP_ID=你的QQ机器人AppID
QQ_SECRET=你的QQ机器人Secret
QQ_ALLOW_FROM=*                     # 或逗号分隔: openid1,openid2
QQ_MSG_FORMAT=plain                 # plain 或 markdown

# -------------------- Agent / Provider --------------------
AGENT_PROVIDER=openai               # openai 或 anthropic
AGENT_MODEL=gpt-4o
OPENAI_API_KEY=你的OpenAI兼容Key
OPENAI_BASE_URL=https://yunwu.ai/v1

# anthropic可选（仅 AGENT_PROVIDER=anthropic 时需要）
ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=

# -------------------- RAG / parse --------------------
QQ_RAG_WORKING_DIR=./rag_storage_by_file
QQ_RUNTIME_STATE_DIR=./rag_storage_qq_test
QQ_UPLOADED_DOCS_DIR=./uploaded_docs
QQ_TARGET_FILE=./example1.pdf       # 启动默认文件；也可在 QQ 中发 /file 文件名 切换
QQ_INGEST_OUTPUT_DIR=./output

# 启动后就绪提示（可选）
QQ_STARTUP_NOTIFY_ENABLED=true
QQ_STARTUP_NOTIFY_MESSAGE=rag agent is ready.
QQ_STARTUP_NOTIFY_CHAT_ID=

PARSER=mineru
PARSE_METHOD=auto
ENABLE_IMAGE_PROCESSING=true
ENABLE_TABLE_PROCESSING=true
ENABLE_EQUATION_PROCESSING=true

# -------------------- Retrieval --------------------
RETRIEVE_TOP_K=20
RETRIEVE_CHUNK_TOP_K=20

# -------------------- Embedding / internal rag --------------------
TEXT_LLM_MODEL=gpt-4o-mini
VISION_LLM_MODEL=gpt-4o
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=3072
EMBEDDING_MAX_TOKEN_SIZE=8192
```

## 3. 启动方式

推荐模块方式：

```bash
python -m client.qq_runtime
```

也支持脚本方式：

```bash
python client/qq_runtime.py
```

## 4. 常见问题

1. 报错 `QQ_APP_ID and QQ_SECRET are required`
- 检查 `.env` 是否在项目根目录
- 检查键名是否拼写正确

2. 报错 `QQ_TARGET_FILE does not exist`
- 把 `QQ_TARGET_FILE` 改成真实存在的文件路径
- 路径建议使用绝对路径，避免工作目录差异

3. 启动很慢
- 若设置了 `QQ_TARGET_FILE`，启动时会先做文档 ingest
- 已建好索引可先清空 `QQ_TARGET_FILE`，启动后通过 `/file 文件名` 进行切换

4. 收不到消息
- 检查 `QQ_ALLOW_FROM` 是否限制了 sender
- 测试阶段可设为 `*`

## 5. 安全建议

1. 不要把真实密钥提交到 Git。
2. 建议把 `.env` 加入 `.gitignore`。
3. 已泄露的 key/secret 应立即在服务端重置。
