<div align="center">
  <p>
    <img src="./assets/mylogo.png" width="80" height="72" alt="SlideRAG Logo">
  </p>
  <h1>SlideRAG</h1>
  <p><strong>English</strong> | <a href="./README_zh.md">简体中文</a></p>
  <p><strong>PPT-Centric Multimodal RAG for Study Preview & Exam Review</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-2b6cb0?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/RAG-Multimodal-0f766e?style=for-the-badge" alt="Multimodal RAG">
    <img src="https://img.shields.io/badge/Agent-Tool%20Calling-b45309?style=for-the-badge" alt="Agent Tool Calling">
    <img src="https://img.shields.io/badge/Channels-Web%20%7C%20QQ%20%7C%20WeChat-334155?style=for-the-badge" alt="Channels">
  </p>
</div>

---

## 🎬 Demo Showcase

This video gives a product-style walkthrough of SlideRAG: it highlights the core capabilities of the system and shows the full user experience from uploading slide files to exploring extracted insights and chatting with the assistant.

<div align="center">
  <video src="./assets/demo.mp4" controls width="900"></video>
  <p><em>SlideRAG product showcase and user workflow recording.</em></p>
</div>

## 🌟 Overview

🎓 SlideRAG is an end-to-end assistant designed specifically for understanding presentation files (PPT/PPTX) as multimodal learning material.

🧠 Unlike plain-text document QA systems, this project treats each slide as a structured multimodal unit that may contain concise bullet text, dense visual cues, tables, and layout-level semantics. The system augments conventional RAG with PPT-oriented preprocessing to recover hidden information that presenters often omit on slides but imply through short phrases, visual context, and page organization.

📌 The project targets two student-centered scenarios:

- 🧭 **Before-class preview**: quickly build a conceptual map of what a lecture deck is about.
- 📖 **Before-exam review**: retrieve key points, relationships, and visual evidence across long slide decks.

🌐 At runtime, users can interact through a web UI, QQ, or WeChat. Under the hood, an agent loop orchestrates retrieval and targeted image understanding to produce grounded answers.

## ✨ Key Features

- 🖼️ **PPT-first multimodal RAG pipeline**: Uses a unified multimodal parser and a graph-and-vector hybrid retrieval engine to support grounded QA across text, images, tables, and equations.
- 🪄 **Hidden-information expansion for concise slides**: Detects high-compression pages and expands implicit content into grounded explanatory text.
- 🔗 **Page-topic extraction and structural linking**: Extracts per-page topics and links related slides to model section-level continuity in long decks.
- 🤝 **Easy to use**: One backend supports Web, QQ, and WeChat, making the assistant accessible in familiar study workflows.

## 🏗️ Architecture

The architecture follows a top-down, retrieval-augmented agent design:

<div align="center">
  <img src="./assets/index.png" alt="SlideRAG Architecture" width="900">
  <p><em>Figure: SlideRAG index-building workflow (RAG Index pipeline).</em></p>
</div>

<div align="center">
  <img src="./assets/agent_loop.png" alt="SlideRAG Agent Runtime Workflow" width="900">
  <p><em>Figure: SlideRAG agent runtime workflow (Agent Loop pipeline).</em></p>
</div>

### 1. 🧾 Parsing & Normalization Layer

- Ingests PPT/PPTX documents and converts them into typed content items (text/image/table/equation).
- Preserves page indices and structural metadata for downstream slide-level reasoning.

### 2. 🔬 PPT-Oriented Preprocessing Layer

- Adds a project-specific enhancement stage after parsing.
- Performs hidden-information candidate detection and grounded expansion.
- Extracts page-level topics and computes topic similarity to connect related slide groups.

### 3. 🗃️ Multimodal Knowledge Layer

- Inserts enriched text + multimodal elements into a unified knowledge storage.
- Organizes entities, relationships, chunks, and file references for hybrid retrieval.

### 4. 🤖 Agent Runtime Layer

- Uses a minimal tool-calling agent loop to decide when and how to use tools.
- Combines retrieval evidence with optional second-pass image understanding.
- Produces final answers with document-grounded evidence rather than free-form generation.

### 5. 🌐 Interaction Layer

- Exposes the same reasoning backend through:
  - Streamlit web application.
  - QQ runtime pipeline.
  - WeChat runtime pipeline.

## 🚀 Quick Start

This section helps you run SlideRAG quickly for web usage, then optionally connect it to QQ or WeChat.

### 1. Clone and install

```bash
git clone https://github.com/Hitlh/SlideRAG.git
cd SlideRAG

# Core dependencies
pip install -e .

# Optional channel dependencies
pip install -e .[qq]
pip install -e .[weixin]
pip install -e .[channels]
```

Because this project focuses on PPT understanding, install LibreOffice as an extra system dependency:

- Ubuntu/Debian: `sudo apt-get install libreoffice`
- Windows: download installer from the official website: https://www.libreoffice.org/
- macOS: `brew install --cask libreoffice`

### 2. Configure environment variables

Create a `.env` file by copying content from `env.project.example`, then fill in your keys and model settings.

> Note: If you want to tune advanced parser/context behavior (for example, `SUMMARY_LANGUAGE`, hidden-expansion options, and context window settings), edit the **Advanced parser/context options (optional)** section in `env.project.example`.

#### 2.1 API keys and base models

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=your_base_url

# Text and vision models used by SlideRAG pipeline
TEXT_LLM_MODEL=gpt-5.4
VLM_MODEL=gpt-5.4
```

#### 2.2 Agent model provider

```env
# Agent provider for rag_agent loop: openai | anthropic
AGENT_PROVIDER=openai
AGENT_MODEL=gpt-5.4

# Anthropic provider settings (only required when AGENT_PROVIDER=anthropic)
# If empty, runtime may fall back to OPENAI_API_KEY / OPENAI_BASE_URL.
ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=
```

### 3. Start the web app

```bash
streamlit run client/app.py
```

After startup, open the Streamlit URL shown in terminal and start asking questions about your PPT files.

## Chat App Integration

SlideRAG can run the same QA agent through QQ and WeChat.

### QQ setup (requires QQ extras)

1. Create a QQ bot.
2. Go to the QQ Open Platform (https://q.qq.com/#/), sign in, and create your bot.
3. In your bot console, open “开发控制” and copy `APPID` and `APPSecret`.
4. Go to “沙箱配置”, then in “在消息列表配置” choose “添加成员”, enter your QQ number, and scan the QR code.
5. Put the files you want to chat with in a folder (default: `./uploaded_docs`).
6. Configure QQ environment variables:

```env
QQ_ENABLED=false                    # Set to true to enable QQ integration
QQ_APP_ID=                          # QQ bot APPID from the Open Platform
QQ_SECRET=                          # QQ bot APPSecret from the Open Platform
QQ_ALLOW_FROM=*                     # Allowed senders; use * to accept all
QQ_TARGET_FILE=                     # Default file to chat with; can switch via /file <filename>
QQ_UPLOADED_DOCS_DIR=./uploaded_docs # Directory that stores your source files

# Startup ready notification
QQ_STARTUP_NOTIFY_ENABLED=true      # Send a startup message when agent is ready
QQ_STARTUP_NOTIFY_MESSAGE=rag agent is ready. # Startup message content
QQ_STARTUP_NOTIFY_CHAT_ID=          # Target chat/user ID for startup notification
```

7. Run QQ backend:

```bash
python3 client/qq_runtime.py
# or
sliderag-qq
```

8. Start chatting. You can switch the active document with: `/file <filename>`.

### WeChat setup (requires WeChat extras)

1. Put the files you want to chat with in a folder (default: `./uploaded_docs`).
2. Configure WeChat environment variables:

```env
WEIXIN_ENABLED=true                # Set to true to enable WeChat integration
WEIXIN_ALLOW_FROM=*                # Allowed senders; use * to accept all
WEIXIN_TARGET_FILE=                # Default file to chat with; can switch via /file <filename>
WEIXIN_UPLOADED_DOCS_DIR=./uploaded_docs # Directory that stores your source files
WEIXIN_STARTUP_NOTIFY_ENABLED=true # Send a startup message when agent is ready
WEIXIN_STARTUP_NOTIFY_MESSAGE=agent is ready. # Startup message content
WEIXIN_STARTUP_NOTIFY_CHAT_ID=     # Target chat/user ID for startup notification
```

3. Run WeChat backend:

```bash
python3 client/weixin_runtime.py
# use -r to force re-login
python3 client/weixin_runtime.py -r
```

4. Scan QR code on first login.
5. Start chatting. You can switch the active document with: `/file <filename>`.

### How to set `ALLOW_FROM` and `STARTUP_NOTIFY_CHAT_ID`

After you send one message in QQ/WeChat, check runtime logs for a line like:

```text
Inbound message: chat_id=..., sender_id=...
```

Use the `sender_id` value for your allowlist and startup notification target.

## 🔗 Related Projects

| Project | Description | Link |
|---|---|---|
| **RAG-Anything** | RAG-Anything: All-in-One RAG Framework | [GitHub](https://github.com/HKUDS/RAG-Anything.git) |
| **nanobot** | nanobot: The Ultra-Lightweight Personal AI Assistant | [GitHub](https://github.com/HKUDS/nanobot.git) |
