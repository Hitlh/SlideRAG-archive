<div align="center">
  <table align="center">
    <tr>
      <td>
        <img src="./assets/mylogo.png" width="70" height="70" alt="PPT-RAG Logo">
      </td>
      <td>
        <h1>PPT-RAG</h1>
      </td>
    </tr>
  </table>
  <p><strong>PPT-Centric Multimodal RAG for Study Preview & Exam Review</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-2b6cb0?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/RAG-Multimodal-0f766e?style=for-the-badge" alt="Multimodal RAG">
    <img src="https://img.shields.io/badge/Agent-Tool%20Calling-b45309?style=for-the-badge" alt="Agent Tool Calling">
    <img src="https://img.shields.io/badge/Channels-Web%20%7C%20QQ%20%7C%20WeChat-334155?style=for-the-badge" alt="Channels">
  </p>
</div>

---

## Overview

PPT-RAG is an end-to-end assistant designed specifically for understanding presentation files (PPT/PPTX) as multimodal learning material.

Unlike plain-text document QA systems, this project treats each slide as a structured multimodal unit that may contain concise bullet text, dense visual cues, tables, and layout-level semantics. The system augments conventional RAG with PPT-oriented preprocessing to recover hidden information that presenters often omit on slides but imply through short phrases, visual context, and page organization.

The project targets two student-centered scenarios:

- **Before-class preview**: quickly build a conceptual map of what a lecture deck is about.
- **Before-exam review**: retrieve key points, relationships, and visual evidence across long slide decks.

At runtime, users can interact through a web UI, QQ, or WeChat. Under the hood, an agent loop orchestrates retrieval and targeted image understanding to produce grounded answers.

## Key Features

- **PPT-first multimodal RAG pipeline**: Built on RAG-Anything + LightRAG for grounded QA across text, images, tables, and equations.
- **Hidden-information expansion for concise slides**: Detects high-compression pages and expands implicit content into grounded explanatory text.
- **Page-topic extraction and structural linking**: Extracts per-page topics and links related slides to model section-level continuity in long decks.
- **Easy to use**: One backend supports Web, QQ, and WeChat, making the assistant accessible in familiar study workflows.

## Architecture

The architecture follows a top-down, retrieval-augmented agent design:

<div align="center">
  <img src="./assets/index.png" alt="PPT-RAG Architecture" width="900">
  <p><em>Figure: PPT-RAG index-building workflow (RAG Index pipeline).</em></p>
</div>

<div align="center">
  <img src="./assets/agent_loop.png" alt="PPT-RAG Agent Runtime Workflow" width="900">
  <p><em>Figure: PPT-RAG agent runtime workflow (Agent Loop pipeline).</em></p>
</div>

### 1. Parsing & Normalization Layer

- Ingests PPT/PPTX documents and converts them into typed content items (text/image/table/equation).
- Preserves page indices and structural metadata for downstream slide-level reasoning.

### 2. PPT-Oriented Preprocessing Layer

- Adds a project-specific enhancement stage after parsing.
- Performs hidden-information candidate detection and grounded expansion.
- Extracts page-level topics and computes topic similarit   y to connect related slide groups.

### 3. Multimodal Knowledge Layer

- Inserts enriched text + multimodal elements into LightRAG-backed storage.
- Organizes entities, relationships, chunks, and file references for hybrid retrieval.

### 4. Agent Runtime Layer

- Uses a minimal tool-calling agent loop to decide when and how to use tools.
- Combines retrieval evidence with optional second-pass image understanding.
- Produces final answers with document-grounded evidence rather than free-form generation.

### 5. Interaction Layer

- Exposes the same reasoning backend through:
  - Streamlit web application.
  - QQ runtime pipeline.
  - WeChat runtime pipeline.
