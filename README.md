# Mini RAG Local

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?logo=ollama&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

Build a retrieval-augmented generation (RAG) pipeline from scratch to understand how document retrieval and language model generation fit together. Everything runs locally with Ollama and NumPy: no external APIs, vector database, Docker or fine-tuning.

**Project status** · Tested locally on Windows 11 with `nomic-embed-text` for embeddings and `qwen2.5:3b` for chat. The included notes are sample educational documents; measured observations from the local run are recorded below.

## How it works

1. Add `.md` or `.txt` files to `docs/`.
2. The script splits each file into overlapping text chunks and sends them in batches to Ollama's embeddings endpoint.
3. Chunk embeddings and source metadata are stored locally in `storage/`.
4. At query time, your question is embedded with the same model. NumPy computes cosine similarity and selects the top-k chunks.
5. The retrieved chunks are passed as context to a local chat model, with instructions to answer only from that context and cite sources as `[Fuente N]`.

RAG **does not update model weights**. The language model stays frozen and receives relevant document excerpts inside its prompt.

## Retrieval and generation are deliberately separate

The CLI separates search from generation so you can see where a RAG failure comes from:

- **`search`** embeds the query and ranks document chunks **without calling the chat model**. Use it to check whether retrieval actually found the answer.
- **`ask`** prints the retrieved chunks and their similarity scores first, then calls the chat model and prints its answer.

## Run locally

Start in the project folder with Python 3.12. These commands use Git Bash on Windows (PowerShell equivalents work as well).

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

`numpy` is the only Python dependency. HTTP requests to Ollama use Python's standard `urllib` module.

### Prepare the Ollama models

You need an embeddings model and a chat model. They do different jobs: the embeddings model turns text into vectors, while the chat model writes the final response.

Defaults used by this project:

| Role | Default model | Purpose |
| --- | --- | --- |
| Embeddings | `nomic-embed-text` | Convert chunks and questions into 768-dimensional vectors |
| Chat | `qwen2.5:3b` | Generate an answer grounded in the retrieved context |

Check which models you already have:

```bash
ollama list
```

If an embedding model is missing, pull one once (about 274 MB for `nomic-embed-text`):

```bash
ollama pull nomic-embed-text
```

If you prefer a different chat model already on your machine, pass its name with `--model`. On Windows, if `ollama` is not on your terminal `PATH`, the executable is commonly located at `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`. If the Ollama service is not running, start it with `ollama serve`.

### Step 1 — Build the index

The repository includes two Spanish sample notes on neural networks and RAG in `docs/`. You can replace them or add your own `.md` and `.txt` files.

```bash
python rag.py index
```

Re-run `index` whenever you add, edit or remove documents. If you change `--embed-model`, rebuild the index so stored vectors and query vectors come from the same model.

### Step 2 — Inspect retrieval (no LLM)

```bash
python rag.py search "¿Por qué hacen falta activaciones no lineales?"
```

The output shows source file, chunk number, cosine similarity score and a text preview for each retrieved chunk.

### Step 3 — Ask with RAG

```bash
python rag.py ask "¿Qué diferencia hay entre RAG y fine-tuning?"
```

Custom chat model and number of retrieved chunks:

```bash
python rag.py ask "¿Qué es el sobreajuste?" --model qwen2.5:3b --top-k 4
```

Other options include `--embed-model`, `--ollama-url` (default: `http://localhost:11434`) and `--batch-size` for indexing.

## Local verification results

On 30 December 2026, the pipeline was executed locally on Windows with `nomic-embed-text` and `qwen2.5:3b` over the two included notes, which produced **4 chunks** of **768-dimensional** vectors:

- For *"¿Por qué hacen falta activaciones no lineales?"*, retrieval ranked the relevant neural-network passage first with cosine similarity **0.614**.
- For the comparison between RAG and fine-tuning, the two passages discussing those concepts ranked first (**0.742** and **0.717**), and the model produced an accurate summary of the difference.
- When asked for NASA's annual budget — information absent from the notes — the model stated that the provided context did not contain that information.
- **Citation behaviour was imperfect:** the first answer omitted citations despite the prompt instructions. After strengthening the prompt, a second run produced citations but also a malformed one (`[Ruvi 1]`) alongside valid ones.

Takeaway: retrieving good passages does not guarantee faithful or well-formatted citations. Inspecting the retrieved context and validating model outputs are essential parts of a RAG system.

## Experiments to understand RAG

- **Out-of-corpus questions:** ask things that do not appear in `docs/` and compare answers with and without prompt restrictions.
- **Effect of `top_k`:** compare `--top-k 1`, `--top-k 4` and `--top-k 10`. Too few chunks may omit evidence; too many may add distracting or contradictory passages.
- **Chunk size and overlap:** edit the defaults in `chunk_text` (`chunk_size=900`, `overlap=150`), rebuild the index and compare retrieval. Smaller chunks isolate topics more tightly but can split an explanation.
- **Keyword vs. semantic wording:** phrase the same question using synonyms or vocabulary different from the source text and check whether cosine similarity still retrieves the right passage.

## Tests

The unit tests cover chunking, cosine ranking and prompt construction. They do not require Ollama or network access:

```bash
python -m unittest -v
```

## Project structure

- `rag.py` — document loading, text chunking, Ollama HTTP client, cosine search, local index persistence and prompt construction.
- `test_rag.py` — unit tests for the core retrieval and prompt logic.
- `docs/` — input documents (two Spanish sample notes included).
- `storage/` — generated embeddings and chunk metadata; excluded from Git.
- `requirements.txt` and `.gitignore` — minimal dependency list and Python ignore rules.

## Scope and limitations

This is an educational implementation. Search scans every vector in NumPy, which is fast and transparent for hundreds or thousands of chunks but not designed for millions. There is no conversational memory across queries, and citation formatting still depends on the chat model.

---

**[Sebastián Patiño](https://github.com/sebasn09)** · Explore. Create. Experiment.
