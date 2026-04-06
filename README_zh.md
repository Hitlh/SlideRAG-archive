<div align="center">
  <p>
    <img src="./assets/mylogo.png" width="80" height="72" alt="SlideRAG Logo">
  </p>
  <h1>SlideRAG</h1>
  <p><a href="./README.md">English</a> | <strong>简体中文</strong></p>
  <p><strong>面向课前预习与考前复习的 PPT 多模态 RAG 系统</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-2b6cb0?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/RAG-Multimodal-0f766e?style=for-the-badge" alt="Multimodal RAG">
    <img src="https://img.shields.io/badge/Agent-Tool%20Calling-b45309?style=for-the-badge" alt="Agent Tool Calling">
    <img src="https://img.shields.io/badge/Channels-Web%20%7C%20QQ%20%7C%20WeChat-334155?style=for-the-badge" alt="Channels">
  </p>
</div>

---

## 🎬 演示视频

这段视频以产品化视角展示了 SlideRAG 的核心能力，并完整演示了用户侧使用流程：从上传课件、查看解析结果，到围绕 PPT 内容进行多轮问答。

<div align="center">
  <a href="https://github.com/user-attachments/assets/f7fda1e1-24a3-45e6-a032-7c51392951bb">点击查看演示视频</a>
</div>

## 🌟 项目概览

🎓 SlideRAG 是一个面向演示文稿（PPT/PPTX）理解场景的端到端智能助手，专注于把课件作为多模态学习材料进行检索与问答。

🧠 与传统纯文本文档问答系统不同，SlideRAG 将每一页幻灯片视为结构化的多模态单元：其中可能包含简短要点、图像线索、表格信息以及版式语义。项目在常规 RAG 流程上增加了面向 PPT 的预处理能力，用于恢复幻灯片中“写得很少但隐含很多”的信息。

📌 该项目主要服务于两个学生场景：

- 🧭 **课前预习**：快速建立整套课件的知识框架与主题脉络。
- 📖 **考前复习**：在长课件中高效定位关键知识点、关系与视觉证据。

🌐 运行时可通过 Web、QQ、微信进行交互。系统底层由 Agent Loop 编排检索与按需图像理解，以生成有依据、可追溯的回答。

## ✨ 核心特性

- 🖼️ **PPT 优先的多模态 RAG 管线**：使用统一多模态解析器与图检索 + 向量检索混合引擎，支持基于文本、图像、表格、公式的可溯源问答。
- 🪄 **面向“高压缩表达”页面的隐式信息扩展**：识别信息密度高、文字简略的页面，并补全为有依据的解释性内容。
- 🔗 **页面主题抽取与结构关联**：抽取页级主题并链接相关页面，建模长课件中的章节连续性。
- 🤝 **多渠道一致体验**：同一后端可接入 Web、QQ、微信，便于在熟悉的学习场景中直接使用。

## 🏗️ 架构设计

整体采用自顶向下的检索增强 Agent 架构：

<div align="center">
  <img src="./assets/index.png" alt="SlideRAG Architecture" width="900">
  <p><em>图：SlideRAG 索引构建流程（RAG Index Pipeline）。</em></p>
</div>

<div align="center">
  <img src="./assets/agent_loop.png" alt="SlideRAG Agent Runtime Workflow" width="900">
  <p><em>图：SlideRAG 运行时流程（Agent Loop Pipeline）。</em></p>
</div>

### 1. 🧾 解析与规范化层

- 接收 PPT/PPTX 文档，并转换为类型化内容单元（文本/图片/表格/公式）。
- 保留页码索引与结构化元信息，供后续页级推理使用。

### 2. 🔬 面向 PPT 的预处理增强层

- 在基础解析后增加项目定制的增强阶段。
- 执行隐式信息候选检测与有依据扩展。
- 抽取页级主题并计算主题相似度，连接相关幻灯片群组。

### 3. 🗃️ 多模态知识层

- 将增强后的文本与多模态元素统一写入知识存储。
- 组织实体、关系、文本块与文件引用，支撑混合检索。

### 4. 🤖 Agent 运行时层

- 通过轻量工具调用循环决定何时、如何调用工具。
- 将检索证据与可选二阶段图像理解融合。
- 输出基于文档证据的回答，而非无依据自由生成。

### 5. 🌐 交互层

- 以同一推理后端支持多入口：
  - Streamlit Web 应用。
  - QQ 运行时通道。
  - 微信运行时通道。

## 🚀 快速开始

本节帮助你先快速启动 Web 版本，再按需接入 QQ 或微信。

### 1. 克隆并安装

```bash
git clone https://github.com/Hitlh/SlideRAG.git
cd SlideRAG

# 核心依赖
pip install -e .

# 可选渠道依赖
pip install -e .[qq]
pip install -e .[weixin]
pip install -e .[channels]
```

由于项目聚焦 PPT 理解，还需要安装 LibreOffice 作为系统依赖：

- Ubuntu/Debian：sudo apt-get install libreoffice
- Windows：从官网下载安装包：https://www.libreoffice.org/
- macOS：brew install --cask libreoffice

### 2. 配置环境变量

将 env.project.example 的内容复制为 .env 文件，并填入你的密钥与模型配置。

> 说明：如果你希望调整更高级的解析/上下文行为（例如 SUMMARY_LANGUAGE、隐式扩展选项、上下文窗口等），请编辑 env.project.example 中的 Advanced parser/context options (optional) 小节。

#### 2.1 API Key 与基础模型

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=your_base_url

# SlideRAG 管线使用的文本与视觉模型
TEXT_LLM_MODEL=gpt-5.4
VLM_MODEL=gpt-5.4
```

#### 2.2 Agent 模型提供方

```env
# rag_agent 循环的提供方: openai | anthropic
AGENT_PROVIDER=openai
AGENT_MODEL=gpt-5.4

# Anthropic 提供方配置（仅在 AGENT_PROVIDER=anthropic 时需要）
# 若留空，运行时可能回退到 OPENAI_API_KEY / OPENAI_BASE_URL。
ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=
```

### 3. 启动 Web 应用

```bash
streamlit run client/app.py
```

启动后，打开终端输出的 Streamlit 地址，即可围绕 PPT 文件开始提问。

## 聊天应用接入

SlideRAG 支持将同一问答 Agent 接入 QQ 与微信。

### QQ 接入（需安装 QQ 扩展依赖）

1. 创建一个 QQ 机器人。
2. 进入 QQ 开放平台（https://q.qq.com/#/），登录并创建机器人。
3. 在机器人控制台进入“开发控制”，复制 APPID 与 APPSecret。
4. 进入“沙箱配置”，在“在消息列表配置”中选择“添加成员”，填写你的 QQ 号并扫码。
5. 将要对话的文件放到目录中（默认：./uploaded_docs）。
6. 配置 QQ 环境变量：

```env
QQ_ENABLED=false                    # 设为 true 启用 QQ 集成
QQ_APP_ID=                          # QQ 开放平台的 APPID
QQ_SECRET=                          # QQ 开放平台的 APPSecret
QQ_ALLOW_FROM=*                     # 允许的发送者，* 表示全部允许
QQ_TARGET_FILE=                     # 默认对话文件，可通过 /file <filename> 切换
QQ_UPLOADED_DOCS_DIR=./uploaded_docs # 源文件存放目录

# 启动就绪通知
QQ_STARTUP_NOTIFY_ENABLED=true      # Agent 就绪后发送启动通知
QQ_STARTUP_NOTIFY_MESSAGE=rag agent is ready. # 启动通知文案
QQ_STARTUP_NOTIFY_CHAT_ID=          # 启动通知目标会话/用户 ID
```

7. 启动 QQ 后端：

```bash
python3 client/qq_runtime.py
# 或
sliderag-qq
```

8. 开始聊天。可通过 /file <filename> 切换当前文档。

### 微信接入（需安装微信扩展依赖）

1. 将要对话的文件放到目录中（默认：./uploaded_docs）。
2. 配置微信环境变量：

```env
WEIXIN_ENABLED=true                # 设为 true 启用微信集成
WEIXIN_ALLOW_FROM=*                # 允许的发送者，* 表示全部允许
WEIXIN_TARGET_FILE=                # 默认对话文件，可通过 /file <filename> 切换
WEIXIN_UPLOADED_DOCS_DIR=./uploaded_docs # 源文件存放目录
WEIXIN_STARTUP_NOTIFY_ENABLED=true # Agent 就绪后发送启动通知
WEIXIN_STARTUP_NOTIFY_MESSAGE=agent is ready. # 启动通知文案
WEIXIN_STARTUP_NOTIFY_CHAT_ID=     # 启动通知目标会话/用户 ID
```

3. 启动微信后端：

```bash
python3 client/weixin_runtime.py
# 使用 -r 可强制重新登录
python3 client/weixin_runtime.py -r
```

4. 首次登录时扫码。
5. 开始聊天。可通过 /file <filename> 切换当前文档。

### 如何设置 ALLOW_FROM 与 STARTUP_NOTIFY_CHAT_ID

在 QQ/微信先发送一条消息，然后查看运行日志中类似下面的内容：

```text
Inbound message: chat_id=..., sender_id=...
```

将其中的 sender_id 用于白名单和启动通知目标。

## 🔗 相关项目

| 项目 | 说明 | 链接 |
|---|---|---|
| **RAG-Anything** | RAG-Anything: All-in-One RAG Framework | [GitHub](https://github.com/HKUDS/RAG-Anything.git) |
| **nanobot** | nanobot: The Ultra-Lightweight Personal AI Assistant | [GitHub](https://github.com/HKUDS/nanobot.git) |
