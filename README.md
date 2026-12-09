<p align="center">
  <img src="assets/banner.png" alt="PaperMind AI Banner" width="100%" />
</p>

<h1 align="center">📄 PaperMind AI</h1>
<p align="center">
  <b>An AI-Powered Academic Research Digest, Grounded Local RAG Assistant & Concept Knowledge Graph Extractor</b>
</p>

<p align="center">
  <a href="https://github.com/ashmit044/papermind-ai/actions"><img src="https://img.shields.io/github/actions/workflow/status/ashmit044/papermind-ai/ci.yml?branch=main&style=flat-square&logo=github&label=CI" alt="CI Status" /></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" /></a>
  <a href="https://streamlit.io"><img src="https://img.shields.io/badge/Streamlit-1.32.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://huggingface.co"><img src="https://img.shields.io/badge/Embeddings-Sentence--Transformers-yellow?style=flat-square" alt="Sentence-Transformers" /></a>
  <a href="https://github.com/facebookresearch/faiss"><img src="https://img.shields.io/badge/VectorDB-FAISS-purple?style=flat-square" alt="FAISS Vector DB" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/ashmit044/papermind-ai?style=flat-square" alt="License" /></a>
</p>

---

## 🌟 Overview

**PaperMind AI** is an open-source, local-first research paper assistant designed for Computer Science students, AI researchers, and developers. Reading long research PDFs can be overwhelming; **PaperMind AI** solves this by automatically parsing papers into structured sections, generating executive digests, indexing document chunks into a dense **FAISS vector store** for grounded RAG Q&A, and extracting interactive **concept co-occurrence knowledge graphs**.

Whether you prefer a terminal command-line tool with rich formatting or a sleek web dashboard, PaperMind AI offers dual interfaces out of the box.

---

## ✨ Core Features

- 📑 **Smart PDF Structure Extraction**: Uses `PyMuPDF` (`fitz`) to parse academic paper sections (*Abstract, Intro, Methods, Experiments, Conclusion*), removing headers/footers and splitting text into overlapping semantic chunks.
- 🛡️ **Safer PDF Handling**: Uploaded PDF originals are parsed in memory rather than persisted in the local cache. Selected model providers may receive retrieved passages and relevant saved notes for answer generation.
- ⚡ **Hybrid Retrieval (RAG)**: Combines `FAISS` semantic search with an in-memory BM25 keyword index using Reciprocal Rank Fusion. Semantic matches find related ideas while lexical matches preserve exact acronyms, identifiers, and technical terminology; citations retain page and section metadata.
- 🔎 **Traceable RAG Answers**: Answers cite retrieved passages inline (`[S1]`), mapped to page and section snippets; missing or unknown citations are clearly flagged.
- 📝 **On-demand AI Research Brief**: With a configured generative model, create and download a structured, citation-backed brief covering a paper's research question, contribution, method, findings, and limitations. Offline mode stays explicitly excerpt-based.
- 🔬 **Cross-paper Research Matrix & Claim Check**: Upload two to five papers, compare them on a research question, or check whether a claim is supported, contradicted, or not found in retrieved passages. Results keep per-paper citations and export to Markdown.
- 🧠 **Paper-scoped memory**: Save your own notes or corrections per paper. Relevant notes can supplement configured model providers, remain visibly separate from paper citations, and are stored locally; this is retrieval memory, not model training.
- 📌 **Executive Paper Summaries**: Generates structured executive digests including key takeaways, methodological novelty, and research limitations.
- 🕸️ **Interactive Concept Knowledge Graph**: Extracts domain concepts and entities into an interactive `NetworkX` & `Plotly` network graph showing central themes and co-occurrence nodes.
- 🖥️ **Dual Interface**:
  - **Streamlit Web App**: A chat-first research workspace with persistent per-paper conversations, page-level citations, light/dark themes, a paper digest, and a concept map.
  - **Rich CLI Utility**: Powered by `typer` and `rich` for quick command-line batch processing.
- 📤 **Multi-Format Export**: Export digests to clean Markdown reports or structured JSON files.
- 🐳 **Docker & CI Ready**: Full Docker containerization and GitHub Actions workflow for automated linting and unit testing with `pytest`.

---

## 📸 Screenshots

<p align="center">
  <img src="assets/screenshots/chat_workspace.png" alt="PaperMind chat-first research workspace with light and dark theme control, paper upload, and suggested questions" width="100%" />
  <br/>
  <i>Chat with a paper, inspect cited passages, and keep your own notes separate from published evidence.</i>
</p>

<br/>

<p align="center">
  <img src="assets/screenshots/cli_demo.png" alt="PaperMind CLI Tool" width="85%" />
  <br/>
  <i>PaperMind AI Command-Line Interface (`papermind digest`) with Rich formatting</i>
</p>

---

## ⚙️ Installation

### 1. Clone Repository & Setup Environment
```bash
git clone https://github.com/ashmit044/papermind-ai.git
cd papermind-ai

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 3. Environment Variables (Optional)
Copy `.env.example` to `.env` if you want to use custom LLM providers like OpenAI or Ollama:
```bash
cp .env.example .env
```

The default `offline` provider is intentionally extractive: it surfaces relevant
passages and does not generate a conversational answer. For synthesized answers,
set `PAPERMIND_LLM_PROVIDER=openai` with `OPENAI_API_KEY`, or use
`PAPERMIND_LLM_PROVIDER=ollama` with a running local Ollama server and the `llama3`
model. The web UI will select the configured provider by default.

---

## 🚀 Quickstart & Usage

### 🌐 Launch Streamlit Web UI
```bash
streamlit run src/papermind/ui/app.py
```
Open `http://localhost:8501` in your browser.

---

### 💻 Command-Line Interface (CLI)

#### 1. Generate Executive Paper Summary & Export Markdown Report
```bash
papermind digest examples/sample_paper.pdf --md --json
```

#### 2. Query Paper via Grounded RAG
```bash
papermind ask examples/sample_paper.pdf "What memory complexity improvement does the proposed model achieve?"
```

#### 3. Display CLI Version
```bash
papermind version
```

---

## 💡 How It Works

```mermaid
graph LR
    PDF[📄 Research PDF] --> Parser[PyMuPDF Chunker]
    Parser --> Embedder[Sentence Transformers]
    Embedder --> VectorDB[(FAISS Index)]
    VectorDB --> RAG[RAG Grounding Engine]
    RAG --> UI[Streamlit UI / CLI]
    Parser --> Graph[NetworkX Entity Graph]
    Graph --> Plotly[Plotly Visualizer]
```

1. **PDF Processing**: `PaperParser` reads PDF byte streams, detects academic section headings via regex, and creates overlapping `TextChunk` models with page metadata.
2. **Hybrid Indexing**: `VectorIndex` computes 384-dimensional normalized embeddings for the `FAISS` index and builds a local BM25 index over the same chunks. Reciprocal Rank Fusion merges the two ranked lists without comparing their different score scales.
3. **Retrieval & Synthesis**: `RAGEngine` retrieves top-$K$ hybrid matches, constructs grounded context prompts with page attributions, and synthesizes answers.
4. **Graph Construction**: `ConceptGraphExtractor` identifies entity co-occurrences and builds node centrality graphs rendered via Plotly.

---

## 🛠️ Project Structure

```
papermind-ai/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI pipeline
├── assets/
│   ├── banner.png               # Repository header banner
│   └── screenshots/             # UI and CLI demonstration screenshots
├── docs/
│   ├── ARCHITECTURE.md          # Technical system design specification
│   └── USAGE_GUIDE.md           # Step-by-step user guide
├── examples/
│   └── quickstart.py            # Standalone python usage script
├── src/
│   └── papermind/
│       ├── __init__.py
│       ├── config.py            # Settings & pydantic configuration
│       ├── embeddings.py        # SentenceTransformers + FAISS vector engine
│       ├── graph.py             # NetworkX concept knowledge graph
│       ├── main.py              # Typer + Rich CLI application
│       ├── parser.py            # PyMuPDF parser & section chunker
│       ├── rag_engine.py        # Grounded RAG Q&A synthesizer
│       ├── summarizer.py        # Executive paper summarizer
│       ├── ui/
│       │   └── app.py           # Streamlit Web App dashboard
│       └── utils/
│           ├── exporter.py      # Markdown & JSON digest exporter
│           └── logger.py        # Loguru console logging utility
├── tests/                       # Pytest unit testing suite
│   ├── test_embeddings.py
│   ├── test_parser.py
│   ├── test_rag.py
│   └── test_summarizer.py
├── Dockerfile                   # Production Docker container definition
├── pyproject.toml               # Package build metadata
├── requirements.txt             # Dependency requirements
├── LICENSE                      # MIT License
└── README.md                    # Project documentation
```

---

## 🧰 Libraries & Technologies Used

| Category | Technology |
|---|---|
| **Core Language** | Python 3.12+ |
| **PDF Extraction** | PyMuPDF (`fitz`) |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Vector Indexing** | `faiss-cpu` |
| **Data & Graphing** | `numpy`, `pandas`, `networkx`, `plotly` |
| **Web UI** | `streamlit` |
| **CLI & Formatting** | `typer`, `rich`, `loguru` |
| **Testing & CI** | `pytest`, `pytest-cov`, `ruff`, `black` |

---

## 🧪 Testing & Verification

Run the test suite with `pytest`:
```bash
pytest --cov=src/papermind tests/
```

Check formatting and linting:
```bash
ruff check src tests
black --check src tests
```

### Retrieval smoke benchmark

To measure whether the current dense retriever finds labeled supporting passages
in a small synthetic dataset, run:

```bash
python scripts/evaluate_retrieval.py --top-k 3
```

The first run may download the configured Sentence Transformers model. The script
reports Recall@k and truncated mean reciprocal rank (MRR@k). Its synthetic examples
are a regression smoke test, not a representative corpus or a claim of research-grade
retrieval quality. See [`evaluations/retrieval_smoke.json`](evaluations/retrieval_smoke.json)
to inspect or extend the labeled cases.

---

## 🔮 Future Improvements

- [ ] Add OCR support via `pytesseract` for scanned PDF papers.
- [ ] Integrate arXiv API for direct search and auto-downloading papers by ID.
- [ ] Expand concept graph extraction using Named Entity Recognition (NER) models (`spaCy`).
- [ ] Add PDF visual canvas annotation overlays for retrieved RAG bounding boxes.

---

## 🤝 Contributing

Contributions, bug reports, and feature ideas are welcome. Please read the
[contribution guide](CONTRIBUTING.md) before opening a pull request, and use the
[issue templates](https://github.com/ashmit044/papermind-ai/issues/new/choose) to
report a problem or propose a feature. When available, issues labelled
`good first issue` or `help wanted` are good starting points.

PaperMind is evolving; proposed features should describe the user problem and
how the result can be tested. Please don't upload papers unless you have the
right to share them.

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

## 👨‍💻 Author

**Ashmit**
- GitHub: [@ashmit044](https://github.com/ashmit044)
- Portfolio / CS AI Student Projects

---

## 🙏 Acknowledgements

- [PyMuPDF](https://github.com/pymupdf/PyMuPDF) for fast PDF text extraction.
- [SentenceTransformers](https://www.sbert.net/) for powerful open embeddings.
- [FAISS](https://github.com/facebookresearch/faiss) by Meta AI Research for fast vector similarity search.
- [Streamlit](https://streamlit.io/) for rapid dashboard prototyping.
