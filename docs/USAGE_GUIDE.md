# 📖 PaperMind AI — User Guide

Welcome to the **PaperMind AI** user guide. This document provides step-by-step instructions for using both the CLI tool and the Streamlit web dashboard.

---

## 💻 1. CLI Usage Guide

PaperMind AI provides a feature-rich command-line interface powered by `typer` and `rich`.

### Commands

#### Generate Executive Paper Digest
```bash
papermind digest path/to/paper.pdf
```
Options:
- `--md` / `--no-md`: Export summary report to Markdown (default: enabled).
- `--json`: Export raw digest data to JSON format.
- `--output-dir PATH`: Directory for saved outputs (default: `./output`).

#### Grounded RAG Question Answering
```bash
papermind ask path/to/paper.pdf "What speedup does the proposed model achieve?"
```
Options:
- `-k`, `--top-k INT`: Number of context chunks to retrieve (default: 3).

#### Display Version
```bash
papermind version
```

---

## 🌐 2. Streamlit Web Dashboard

To launch the web user interface:

```bash
streamlit run src/papermind/ui/app.py
```

### Dashboard Tabs
1. **📌 Executive Digest**: View paper title, pages, chunk count, overview, methodology, key findings, and download Markdown/JSON reports.
2. **💬 Grounded RAG Q&A**: Interactive chat interface to ask questions about the document with inline page citations.
3. **🕸️ Concept Graph**: Interactive Plotly network visualizer showing concept centrality and co-occurrence nodes.

### Compare multiple papers
1. Upload two to five PDFs under **Compare papers** in the sidebar.
2. Select **Compare papers** in the research workspace switcher.
3. Enter a shared research question and choose how many evidence passages to retrieve from each paper.
4. Choose **Compare papers** to build a matrix, or **Verify a claim** to check a statement against the selected papers. Expand citations to inspect each source passage, then download the result as Markdown.

The comparison index is built in memory. When a generative provider is selected, retrieved passages from each uploaded paper are sent to that provider; offline mode returns cited evidence excerpts without synthesizing a comparison.

---

## ⚙️ 3. Configuration & Environment Variables

Copy `.env.example` to `.env` to configure custom model parameters:

```env
PAPERMIND_LLM_PROVIDER=offline
PAPERMIND_EMBEDDING_MODEL=all-MiniLM-L6-v2
PAPERMIND_CHUNK_SIZE=500
PAPERMIND_CHUNK_OVERLAP=50
OPENAI_API_KEY=your_key_here
```

`offline` is an evidence-excerpt mode, not a generative model. To get direct answers
composed in natural language, set `PAPERMIND_LLM_PROVIDER=openai` and provide an API
key, or choose `ollama` and run the local Ollama server with the `llama3` model. The
UI defaults to the provider configured here. If a selected model is unavailable,
PaperMind falls back to evidence excerpts.
