# QQ Runtime 正式版 `.env` 配置说明

本说明对应启动文件：
- `rag_agent/channels/qq_runtime_prod.py`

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
- `litellm`（当 `AGENT_PROVIDER=litellm`）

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
AGENT_PROVIDER=openai               # openai 或 litellm
AGENT_MODEL=gpt-4o
OPENAI_API_KEY=你的OpenAI兼容Key
OPENAI_BASE_URL=https://yunwu.ai/v1

# litellm可选（仅 AGENT_PROVIDER=litellm 时需要）
LITELLM_API_KEY=
LITELLM_BASE_URL=
LITELLM_PROVIDER_NAME=

# -------------------- RAG / parse --------------------
QQ_RAG_WORKING_DIR=./rag_storage_qq_prod
QQ_TARGET_FILE=./example1.pdf       # 建议写绝对路径或相对项目根路径
QQ_INGEST_BEFORE_START=true
QQ_INGEST_OUTPUT_DIR=./output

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
python -m rag_agent.channels.qq_runtime_prod
```

也支持脚本方式：

```bash
python rag_agent/channels/qq_runtime_prod.py
```

## 4. 常见问题

1. 报错 `QQ_APP_ID and QQ_SECRET are required`
- 检查 `.env` 是否在项目根目录
- 检查键名是否拼写正确

2. 报错 `QQ_TARGET_FILE does not exist`
- 把 `QQ_TARGET_FILE` 改成真实存在的文件路径
- 路径建议使用绝对路径，避免工作目录差异

3. 启动很慢
- 若 `QQ_INGEST_BEFORE_START=true`，会先做文档 ingest
- 已建好索引可改成 `false` 加速启动

4. 收不到消息
- 检查 `QQ_ALLOW_FROM` 是否限制了 sender
- 测试阶段可设为 `*`

## 5. 安全建议

1. 不要把真实密钥提交到 Git。
2. 建议把 `.env` 加入 `.gitignore`。
3. 已泄露的 key/secret 应立即在服务端重置。
