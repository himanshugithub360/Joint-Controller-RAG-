# Stage 2: Retrieval infrastructure and retrieval cache

**Status: done** (commit e10ce4d) · Report: [reports/STAGE_2_REPORT.md](../../reports/STAGE_2_REPORT.md)

## Why this stage is needed

The controller's main decision is *whether and how much to retrieve*. For that decision to mean
anything, retrieval must be the same retriever and corpus that prior work (Search-R1, AutoSearch)
used, and it must give identical results every time a query is repeated. Searching a 21-million-passage
index is also slow, so doing it once and caching the results is what makes the later stages affordable.

## Purpose

- Reproduce Search-R1's retriever: E5-base-v2 embeddings over the Wikipedia 2018 corpus (21,015,324 passages) with its prebuilt flat index.
- Provide one function, `retrieve(queries, k)`, that every later stage uses, memoised by exact query string.
- Pre-fill the top-10 passages for every question in every split, and store passage text once.

## What was expected (done-when)

Every question in every split has 10 cached E5 passages (and BM25 passages, needed only for robustness experiment E6).

## What was done and the outcome

- 9,120 queries retrieved (all questions + 1 sanity query); 84,404 distinct passages stored.
- One full encoding and index pass took 38.5 min (254 ms per query amortised) on the workstation CPU.
- Sanity check: "Who wrote Hamlet?" returns the play's passage at rank 3 (two "Hamlet (band)" passages rank above it, a known dense-retrieval weakness on very short queries).
- Answer recall@3 on the test samples ranges from 14.6% (MuSiQue) to 71.8% (NQ); recall@10 from 26.4% to 84.4%. Multi-hop sets are hard for a single search, which is exactly why the controller may need several retrieval steps.

## Departures from the plan

- **Exact search on CPU instead of a GPU FAISS server**: the index is streamed from disk and searched in torch, giving the same top-k as Search-R1's flat index without needing a large GPU. Results are memoised in SQLite.
- **BM25 not built yet**: Pyserini needs Java 21; only experiment E6 uses BM25.

## Files in `code/`

| File | Role |
|---|---|
| `scripts/s02_build_retrieval_cache.py` | Builds the cache for every split |
| `src/budgetrag/retrieval/e5.py` | E5 query encoder, same as Search-R1's server |
| `src/budgetrag/retrieval/flat_index.py` | Exact inner-product search streamed from disk |
| `src/budgetrag/retrieval/corpus.py` | Random access to corpus passages |
| `src/budgetrag/retrieval/memo.py` | Persistent query memo |
| `src/budgetrag/retrieval/client.py` | `retrieve(queries, k)` entry point |
| `tests/test_retrieval.py` | Flat search = FAISS, memo determinism, K-slicing |

## Feeds into

Stage 3 prompts use these passages; Stages 4 and 6 search sub-queries through the same client; Stage 13's Search-R1 agents search the same index.
