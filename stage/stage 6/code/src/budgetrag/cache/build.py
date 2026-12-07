# ====================================================================================================
# Stage 6: Building the outcome cache
# Source: src/budgetrag/cache/build.py (reference copy; the code that runs is the original)
# Role in this stage: Builds trees of LLM calls level by level, with a generation store that reuses finished calls.
# ====================================================================================================

"""Workstation helpers for building trees of LLM calls (Stage 4 pilot, Stage 6 outcome cache).

Store     passage text by doc id (data/passages.parquet, the wiki-18 corpus for the rest)
gen_key   identity of one LLM call: model, rendered prompt and decoding settings
GenStore  every finished call, keyed by gen_key (SQLite), so no call is ever run twice:
          Stage 6 reuses what the Stage 4 pilot already generated for the same prompt
retrieve  E5 top-k for a list of queries (memoised), with progress printing
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

from budgetrag.config import repo_path

GEN_FIELDS = ("text", "n_in", "n_out", "mean_logprob", "finish_reason", "gpu_s")


class Store:
    """Passage text by doc id: data/passages.parquet first, the wiki-18 corpus for the rest
    (new passages are appended to passages.parquet so later stages find them)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.path = repo_path(cfg.paths.passages)
        self.df = pd.read_parquet(self.path).set_index("doc_id")

    def ensure(self, doc_ids) -> None:
        missing = sorted(set(int(d) for d in doc_ids) - set(self.df.index))
        if not missing:
            return
        from budgetrag.retrieval.corpus import Corpus
        c = Corpus(repo_path(self.cfg.paths.corpus_jsonl), repo_path(self.cfg.paths.corpus_offsets))
        new = pd.DataFrame(c.get(missing)).set_index("doc_id")
        c.close()
        self.df = pd.concat([self.df, new])
        tmp = self.path.with_suffix(".tmp")
        self.df.reset_index().to_parquet(tmp, index=False)
        tmp.replace(self.path)
        print(f"    {len(missing)} new passages added to {self.path.name}")

    def docs(self, ids) -> list[dict]:
        return [{"title": self.df.at[int(i), "title"], "text": self.df.at[int(i), "text"]} for i in ids]


def gen_key(model: str, prompt: str, max_tokens: int, stop) -> str:
    h = hashlib.sha1()
    for part in (model, prompt, str(int(max_tokens)), json.dumps(list(stop))):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


class GenStore:
    """Finished LLM calls by gen_key. Greedy decoding: one output per key."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS gens (key TEXT PRIMARY KEY, model TEXT, text TEXT, n_in INT, "
                        "n_out INT, mean_logprob REAL, finish_reason TEXT, gpu_s REAL, source TEXT)")
        self.db.commit()

    def has(self, keys) -> set[str]:
        keys, out = list(keys), set()
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            q = f"SELECT key FROM gens WHERE key IN ({','.join('?' * len(chunk))})"
            out.update(r[0] for r in self.db.execute(q, chunk))
        return out

    def get(self, keys) -> pd.DataFrame:
        keys, rows = list(dict.fromkeys(keys)), []
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            q = f"SELECT key, model, {', '.join(GEN_FIELDS)}, source FROM gens WHERE key IN ({','.join('?' * len(chunk))})"
            rows += self.db.execute(q, chunk).fetchall()
        return pd.DataFrame(rows, columns=["key", "model", *GEN_FIELDS, "source"])

    def put(self, rows: pd.DataFrame, source: str) -> int:
        """rows: key, model + GEN_FIELDS. Existing keys are kept (first output wins)."""
        before = self.count()
        self.db.executemany(
            f"INSERT OR IGNORE INTO gens VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(r.key, r.model, r.text if isinstance(r.text, str) else "", int(r.n_in), int(r.n_out),
              None if pd.isna(r.mean_logprob) else float(r.mean_logprob), r.finish_reason, float(r.gpu_s), source)
             for r in rows.itertuples()])
        self.db.commit()
        return self.count() - before

    def has_source(self, prefix: str) -> bool:
        return self.db.execute("SELECT 1 FROM gens WHERE source LIKE ? LIMIT 1", (prefix + "%",)).fetchone() is not None

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM gens").fetchone()[0]

    def close(self) -> None:
        self.db.close()


def retrieve(cfg, queries: list[str]) -> tuple[list[list[tuple[int, float]]], dict]:
    """E5 top-k (doc id, score) per query (memoised in the retrieval memo), plus timing."""
    from budgetrag.retrieval.client import E5Retriever
    wiki = repo_path(cfg.paths.wiki18)
    retr = E5Retriever([wiki / p for p in cfg.paths.index_parts], repo_path(cfg.paths.retrieval_memo),
                       cfg.models.retriever, store_k=cfg.retrieval.topk)
    t0, last = time.time(), [0.0]

    def progress(done, total):
        if time.time() - last[0] > 120 or done == total:
            last[0] = time.time()
            print(f"    {done / total:6.1%} of index scanned, {time.time() - t0:.0f} s", flush=True)

    n_new = len(set(queries)) - len(retr.memo.get_many(retr.name, list(set(queries)), cfg.retrieval.topk))
    hits = retr.retrieve(queries, k=cfg.retrieval.topk, progress=progress)
    retr.close()
    timing = {"queries": len(queries), "distinct": len(set(queries)), "new": n_new, "seconds": time.time() - t0}
    print(f"    retrieved {len(queries)} queries ({n_new} new) in {timing['seconds']:.0f} s")
    return [[(int(d), float(x)) for d, x in h] for h in hits], timing


__all__ = ["Store", "gen_key", "GenStore", "GEN_FIELDS", "retrieve"]
