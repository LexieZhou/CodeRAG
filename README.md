# CodeRAG 💎

An agentic **Code Retrieval-Augmented Generation (RAG)** framework that combines multi-source retrieval strategies with iterative refinement to intelligently search and understand code repositories.

## ✨ Features

### Key Design Principles

- **🚀 Multi-Agent Architecture**: Parallel retrieval using N-gram matching, semantic embeddings, and graph relationships
- **🔄 Iterative Refinement**: Automatically refines queries up to 3 iterations until sufficient confidence is achieved
- **🧠 Intelligent Reranking**: Uses Qwen3-Reranker-0.6B for lightweight, accurate result scoring
- **🌳 AST-Aware Chunking**: Preserves code structure using syntax tree analysis
- **🕸️ Code Knowledge Graph**: Uses multi-language parser and builds a Neo4j-backed knowledge graph that captures in-file and cross-file relationships.
- **🖥️ Dual Interface**: Both CLI and interactive web UI (Streamlit)
- **🔒 Type Safety**: Pydantic models throughout with Pydantic AI for LLM calls
- **🌐 Language Agnostic**: Supports Python, Java, JavaScript, TypeScript

## 🏗️ Architecture

```
User Query → MainOrchestrator
    ↓
[Parallel Retrieval Block]
    ├── NGramAgent (BM25 text matching)
    ├── EmbeddingAgent (ChromaDB semantic search)
    └── GraphAgent (Neo4j relationship queries)
    ↓
QwenReranker (score & deduplicate)
    ↓
SufficiencyEvaluator (confidence check)
    ↓
┌─→ If Sufficient: ResponseGenerator → Final Answer
└─→ If Insufficient: QueryRefinement → [Loop back]
```

## 📋 Prerequisites

- **Python 3.12+** (required for modern type hints and async features)
- **[uv](https://github.com/astral-sh/uv)** - Fast Python package manager
- **Neo4j Database** (for graph-based retrieval)

## 🚀 Quick Start

### Prerequisite

1. Clone the repository:
```bash
git clone <repository-url>
cd CodeRAG
```

2. Install dependencies using uv:
```bash
uv sync
```

3. Start Neo4j for graph-based retrieval:
```bash
neo4j start
```

### Basic Usage

#### Step1: 🧬 Build Knowledge Graph
```bash
uv run python codeKGbuilder/graph_builder.py /path/to/repo task_id
```
#### Step2: 🖥️ Web Interface (Recommended)

Launch the interactive Streamlit interface:
```bash
uv run streamlit run app.py
```

#### Step2: 💻 Interactive Command Line Interface
```bash
uv run python main.py --repo /path/to/repo --max-iterations 3
```

### Running Benchmark Testing

```bash
uv run python test_eval/benchmark_eval.py --benchmark-data test.jsonl --repo-path test/repo/path
```

## 🔧 Configuration

All configuration is centralized in `coderag/config/settings.py`. To modify settings, directly edit the class attributes in `Settings`:

Key configuration sections:
- **LLM settings**: Models, API keys, endpoints, retries
- **Neo4j settings**: Database connection credentials  
- **Reranker settings**: Model, device, diversity parameters
- **Retrieval settings**: Window sizes, iterations, thresholds
- **Embedding settings**: Model, device, storage paths

## 📦 Key Dependencies

- **Pydantic AI** - Type-safe LLM interactions
- **ChromaDB** - Vector database for embeddings
- **Neo4j** - Graph database for code relationships
- **Sentence Transformers** - Code embedding generation
- **LlamaIndex** - AST-based code splitting
- **Streamlit** - Web UI framework
- **Qwen3-Reranker** - Lightweight reranking model
- **Loguru** - Beautiful logging

## 🏛️ Project Structure

```
CodeRAG/
├── main.py                 # CLI entry point
├── app.py                  # Streamlit web interface
├── coderag/
│   ├── agents/            # Retrieval agents (NGram, Embedding, Graph)
│   ├── orchestrators/     # Main, Retrieval, Sync orchestrators
│   ├── evaluators/        # Sufficiency evaluation
│   ├── config/           # Settings and model configuration
│   └── utils/            # AST windowing, utilities
├── examples/             # Component testing scripts
├── test_eval/           # Benchmark evaluation
└── data/               # Persistent storage (ChromaDB, caches)
```

## 📊 Performance

- **AST-based chunking**: ~5x fewer chunks than line-based
- **Parallel retrieval**: All agents run concurrently

## Acknowledgments

- Built with [Pydantic AI](https://ai.pydantic.dev/) for type-safe LLM interactions
- Uses [LlamaIndex](https://www.llamaindex.ai/) for AST-aware code splitting
- Powered by [ChromaDB](https://www.trychroma.com/) and [Neo4j](https://neo4j.com/)
- Reranking by [Qwen](https://github.com/QwenLM/Qwen)