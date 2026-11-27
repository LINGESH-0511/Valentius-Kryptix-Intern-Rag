# Document RAG Lab — AI-3 Internship Milestone

A from-scratch retrieval-augmented generation project: real Python documentation, token-aware chunking, BGE embeddings, persistent ChromaDB and API-based answer generation with citations. No Ollama or LangChain required.

## Architecture

```mermaid
flowchart TD
    A[Real documents] --> B[Text loader]
    B --> C[350-token chunks with 60-token overlap]
    C --> D[BGE embeddings]
    D --> E[(Persistent ChromaDB)]
    Q[User question] --> F[Question embedding]
    F --> E
    E --> G[Top-k retrieved chunks]
    G --> H[Grounded prompt]
    Q --> H
    H --> I[Groq API]
    I --> J[Answer with source citations]
```

## Setup (Windows PowerShell)

Python 3.11 is recommended. Internet is needed for dependencies, source documents, the initial embedding-model download and LLM calls.

```powershell
conda create -n rag-intern python=3.11 -y
conda activate rag-intern
python -m pip install -r requirements.txt
Copy-Item v.env.example v.env  # only if v.env does not already exist
python -m rag.cli prepare
python -m rag.cli ingest
python -m unittest discover -s tests -v
python -m rag.cli evaluate
```

The `prepare` command downloads four full chapters from the official CPython repository (tag `v3.12.10`), validates the corpus word count and records provenance and hashes. It also creates a project-specific verification manifest. See `data/README.md`. The Python license is included when the documents are downloaded. Commit the downloaded public documents and their license, not your local vector database.

The `ingest` command prints sample chunks, embeds documents on CPU and rebuilds the local Chroma collection. The embedding model is BAAI/bge-small-en-v1.5 (384 dimensions, 512-token context). Chunk size 350, overlap 60, cosine distance, top-k 4. Lower distance indicates greater similarity; it is not a calibrated confidence score.

## Retrieval without an API key

```powershell
python -m rag.cli retrieve "How do try and except work in Python?"
python -m rag.cli evaluate
```

`evaluate` checks whether the top results contain expected source files and key evidence. It does not call the LLM. The unit tests cover chunk overlap, invalid inputs, prompt construction and comparison scoring.

## API-based generation

Create a Groq API key at https://console.groq.com/keys and put it only in `v.env`:

```dotenv
GROQ_API_KEY=your_actual_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b
```

The repository tracks `v.env.example` only. `v.env` and the vector database are ignored. The default model is configurable. Provider quotas or account restrictions may apply. Retrieved passages are sent to the API; do not index confidential material without permission.

```powershell
python -m rag.cli ask "How do try and except work in Python?"
python -m rag.cli plain "How do try and except work in Python?"
python -m rag.cli compare --write-readme
python -m streamlit run app.py
```

The UI offers retrieval-only, RAG, plain LLM and side-by-side comparison modes. For reproducible submission evidence use the CLI comparison command, which updates the section below with actual model responses and retrieval checks. If you add documents, re-run `ingest`.

## RAG vs. plain LLM evidence

<!-- COMPARISON_START -->

**Not run yet.** After adding a real key locally, execute `python -m rag.cli compare --write-readme`. The same question and model are used with and without retrieval. The expected reference comes from the actual downloaded files. No model responses or pass results are fabricated.

<!-- COMPARISON_END -->

## Project structure

```text
rag/
  config.py       environment and settings
  corpus.py       download and provenance manifest
  loaders.py      text/PDF loading
  chunking.py     token-aware overlapping chunks
  store.py        embeddings and persistent Chroma search
  llm.py          prompt construction and API calls
  evaluate.py     retrieval and comparison checks
  cli.py          terminal interface
app.py            Streamlit interface
tests/            offline unit tests
data/docs/        downloaded corpus and optional documents
v.env.example     safe configuration template
requirements.txt  dependencies
```

## Limitations

- First-time installation and embedding downloads need internet; live LLM requests need a valid API key.
- The supplied RST files are indexed as text; scanned PDFs need OCR and are not supported by this implementation.
- Semantic search may miss evidence; the grounding prompt reduces but does not eliminate hallucinations. Inspect sources.
- The controlled comparison demonstrates one corpus-specific fact, not overall model accuracy.

## References

- [CPython tutorial source](https://github.com/python/cpython/tree/v3.12.10/Doc/tutorial)
- [Chroma](https://docs.trychroma.com/)
- [BGE embedding model](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [Groq API](https://console.groq.com/docs/openai)
