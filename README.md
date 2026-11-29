# AggieChat

RAG pipeline over historical Texas A&M newspapers (The Battalion, The Texas Aggie,
Daily Bulletin/Reveille) harvested from the TAMU Libraries Open ONI collection.

## Pipeline (one branch per module)

| Branch | Module | Purpose |
|---|---|---|
| `data_prep` | `data_scraper.py`, `data_cleaner.py` | Harvest OCR pages, clean and chunk them |
| `indexer` | `indexer.py` | Embed chunks (Ollama) into a ChromaDB vector index |
| `fts_index` | `fts_index.py` | Build a SQLite FTS5 keyword index |
| `retrieval` | `bm25_search.py`, `filters.py` | BM25 search and query metadata filters |
| `rag_pipeline` | `rag_pipeline.py`, `reranker.py` | Hybrid retrieval, rerank, generation, grounding check |
| `api` | `api.py` | FastAPI service (`/chat`, `/chat/stream`, `/retrieve`, ...) |
| `app` | `app.py` | Streamlit chat UI |

Shared settings live in `config.py` (on `main`); `utils.py` holds small shared helpers.
Each branch builds on the previous one.

## Running

```
pip install -r requirements.txt
python data_scraper.py --max-pages 20   # pilot harvest -> data/raw
python data_cleaner.py                  # clean + chunk -> data/chunks
python indexer.py                       # vector index -> chroma_db/
python fts_index.py                     # keyword index -> fts_index.db
uvicorn api:app --port 8000             # API (needs `ollama serve` running)
streamlit run app.py                    # UI
```

Data, `chroma_db/` and `*.db` files are not committed; regenerate them with the steps above.
Set `OLLAMA_HOST` to point at a non-default Ollama server and `API_BASE` for the UI.

## Evaluation Process

AggieChat was evaluated using a benchmark of 60 questions, including 57 answerable questions and 3 unanswerable questions. The system uses hybrid vector/BM25 retrieval, reranking, and the local `llama3.2:1b` model to generate answers.

### Answer quality

| Metric | GPT-5.4-mini | Gemini 3.5 Flash | Claude Sonnet 5 |
|---|---:|---:|---:|
| Overall score | 3.26 / 5 | 2.94 / 5 | 2.62 / 5 |
| Correctness | 3.07 / 5 | 2.52 / 5 | 2.42 / 5 |
| Faithfulness | 3.80 / 5 | 3.02 / 5 | 2.63 / 5 |
| Answer relevance | 3.13 / 5 | 3.12 / 5 | 2.70 / 5 |
| Context relevance | 3.05 / 5 | 3.12 / 5 | 2.73 / 5 |
| Response behavior accuracy | 48.3% | 36.7% | 36.7% |

The overall score is the unweighted mean of the four judge ratings: correctness, faithfulness, answer relevance, and context relevance.

### Retrieval and pipeline metrics

Retrieval quality was measured by comparing retrieved source IDs with expected source IDs at a context size of five. Source precision, recall, and F1 are calculated at the document level, using one expected source for each answerable question.

| Metric | GPT-5.4-mini | Gemini 3.5 Flash | Claude Sonnet 5 |
|---|---:|---:|---:|
| Source precision | 0.525 | 0.525 | 0.525 |
| Source recall | 0.544 | 0.544 | 0.544 |
| Source F1 | 0.534 | 0.534 | 0.534 |

The retrieval metrics describe the evaluated system and are the same across all three evaluations. The pipeline grounded rate is shown as not reported for GPT because that metric was absent from its evaluation report.

These are early results from a benchmark covering a limited number of newspaper issues.

### Rerun the benchmark

From the project root, export your TAMU API credentials and run the evaluation script:

```bash
export TAMUS_API_KEY="your_api_key_here"
export TAMUS_MODEL="AI MODEL"
python -m evaluation.evaluation
```

The per-question evaluation report is written to `evaluation/results/eval_results.json`. The exported environment variables only apply to the current terminal session. If a new terminal session is opened, the environment variables must be exported again before rerunning the benchmark.

## Notes

- The corpus is heavily skewed toward The Battalion (~94% of harvested pages), so
  unfiltered searches favour it.
- Paths in `config.py` are resolved relative to the repo, so scripts work from any directory.
