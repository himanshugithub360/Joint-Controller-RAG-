"""Stage 8: observation features and the complexity classifier (plan Stage 8).

    python scripts/s08_features.py export        # questions -> kaggle/stage8/questions.jsonl.gz (pushed to main)
    #   Kaggle: bash kaggle/run_stage8.sh; unzip stage8_classifier.zip into data/stage8/
    python scripts/s08_features.py classifier    # check the Kaggle outputs, write class probabilities per question
    python scripts/s08_features.py embed         # E5 question embeddings; PCA to 64 fitted on the train pool
    python scripts/s08_features.py build         # 82 budget-free features per cache node -> cache column
                                                 # "features"; scaler from the train pool
    python scripts/s08_features.py check         # cache features == live features on 100 gate nodes
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402


def out_dir(cfg) -> Path:
    d = repo_path(cfg.features.out)
    d.mkdir(parents=True, exist_ok=True)
    return d


def questions(cfg) -> pd.DataFrame:
    return pd.read_parquet(repo_path(cfg.paths.questions), columns=["qid", "split", "dataset", "question", "hops"])


def cmd_export(cfg) -> None:
    q = questions(cfg)
    f = repo_path("kaggle/stage8/questions.jsonl.gz")
    f.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, "wt", encoding="utf-8") as g:
        for r in q.itertuples():
            g.write(json.dumps({"qid": r.qid, "question": r.question}, ensure_ascii=False) + "\n")
    print(f"{len(q)} questions -> {f} ({f.stat().st_size / 1e3:.0f} kB)")


# ---- classifier ---------------------------------------------------------------------------

def cmd_classifier(cfg) -> None:
    """Check the Kaggle run (sweep, rescored validation accuracy) and keep the probabilities."""
    d = out_dir(cfg) / "stage8_classifier"
    sweep = json.loads((d / "sweep.json").read_text())
    resc = json.loads([x for x in (d / "logs" / "valid_rescored.txt").read_text().splitlines() if x.startswith("{")][0])
    p = pd.read_csv(d / "question_probs.csv")
    q = questions(cfg)
    if set(p.qid) != set(q.qid):
        raise SystemExit(f"probabilities for {len(set(p.qid) & set(q.qid))} of {len(q)} questions")
    if abs(resc["final_acc_score"] - sweep["best_valid_acc"]) > 1e-9:
        raise SystemExit(f"rescoring gives accuracy {resc['final_acc_score']}, run_classifier {sweep['best_valid_acc']}")
    p = q.merge(p, on="qid")
    p["hops"] = p.hops.fillna(1)
    summary = {
        "label_set": sweep["llm_labels"], "valid_acc_by_epochs": sweep["valid_acc_by_epochs"],
        "best_epochs": sweep["best_epochs"], "valid_acc": sweep["best_valid_acc"],
        "valid_acc_rescored": resc["final_acc_score"],
        "pred_share_by_dataset": p.groupby("dataset").pred.value_counts(normalize=True).unstack(fill_value=0)
                                  .round(3).to_dict("index"),
        "mean_probs_by_hops": p[p.dataset == "musique"].groupby("hops")[["p_A", "p_B", "p_C"]].mean().round(3)
                              .to_dict("index"),
    }
    p[["qid", "p_A", "p_B", "p_C", "pred"]].to_parquet(out_dir(cfg) / "complexity.parquet", index=False)
    (out_dir(cfg) / "classifier.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


# ---- question embeddings --------------------------------------------------------------------

def cmd_embed(cfg) -> None:
    from budgetrag.features import PCA
    from budgetrag.retrieval.e5 import E5QueryEncoder
    q = questions(cfg)
    enc = E5QueryEncoder(cfg.models.retriever)
    emb = enc.encode(list(q.question))
    ntok = [len(enc.tokenizer(x, add_special_tokens=False).input_ids) for x in q.question]
    tr = (q.split == "train_pool").to_numpy()
    pca = PCA.fit(emb[tr], int(cfg.features.pca_dim))
    pca.save(out_dir(cfg) / "pca.npz")
    pd.DataFrame({"qid": q.qid, "n_tokens": ntok, "emb": list(emb)}).to_parquet(out_dir(cfg) / "question_emb.parquet",
                                                                              index=False)
    print(f"{len(q)} questions embedded ({emb.shape[1]} dims); PCA on {tr.sum()} train-pool questions keeps "
          f"{pca.explained.sum():.1%} of the variance in {len(pca.explained)} dims")


def question_records(cfg) -> dict:
    from budgetrag.features import PCA, QuestionRecord
    e = pd.read_parquet(out_dir(cfg) / "question_emb.parquet")
    c = pd.read_parquet(out_dir(cfg) / "complexity.parquet").set_index("qid")
    pca = PCA.load(out_dir(cfg) / "pca.npz")
    z = pca.transform(np.stack(e.emb.to_numpy()))
    return {qid: QuestionRecord(z[i], c.loc[qid, ["p_A", "p_B", "p_C"]].to_numpy(np.float64), int(n))
            for i, (qid, n) in enumerate(zip(e.qid, e.n_tokens))}


class PassageNorm:
    """normalize_answer('title text') per doc id, cached."""

    def __init__(self, cfg):
        from budgetrag.cache.build import Store
        self.store = Store(cfg)
        self.memo: dict[int, str] = {}

    def __call__(self, d: int) -> str:
        if d not in self.memo:
            from budgetrag.eval.metrics import normalize_answer
            if d not in self.store.df.index:
                self.store.ensure([d])
            r = self.store.df.loc[d]
            self.memo[d] = normalize_answer(f"{r['title']} {r['text']}")
        return self.memo[d]


def scales(cfg):
    from budgetrag.features import Scales
    f = cfg.features
    return Scales(qlen=float(f.qlen_scale), tokens=float(f.tokens_scale), passages=float(f.passages_scale),
                  max_k=float(max(cfg.retrieval.K_choices)))


def hits_for(memo_path: Path, queries: list[str], k: int) -> dict[str, list[int]]:
    from budgetrag.retrieval.memo import RetrievalMemo
    m = RetrievalMemo(memo_path)
    got = m.get_many("e5", [x for x in queries if isinstance(x, str)], k)
    m.close()
    return {q: ids for q, (ids, _) in got.items()}


def chains(rows: pd.DataFrame, hits: dict, n_in: dict) -> dict:
    """NodeRecord per (qid, path) of the given node rows (one per node). Columns: qid, path, depth,
    doc_ids, doc_scores, search_query, tentative, tent_logprob, key_tentative, key_subquery."""
    from budgetrag.cache import tree
    from budgetrag.features import NodeRecord
    out = {}
    for r in rows.sort_values("depth").itertuples():
        hs = hits.get(r.search_query) if r.depth > 0 else []
        if hs is None:
            raise SystemExit(f"no stored hits for the query of {r.qid} {r.path!r}")
        k = int(r.path.rsplit("-", 1)[-1]) if r.path else 0
        rec = NodeRecord(depth=int(r.depth), k=k, doc_ids=[int(x) for x in r.doc_ids],
                         doc_scores=[float(x) for x in r.doc_scores], hits=hs, tentative=r.tentative or "",
                         tent_logprob=float(r.tent_logprob), n_in_tentative=int(n_in[r.key_tentative]),
                         n_in_subquery=int(n_in[r.key_subquery]) if isinstance(r.key_subquery, str) else 0)
        par = tree.parent(r.path)
        out[(r.qid, r.path)] = (out[(r.qid, par)] if par is not None else []) + [rec]
    return out


# ---- features for the cache ------------------------------------------------------------------

def cache_nodes(cfg) -> pd.DataFrame:
    """One row per cached (question, node): evidence, query, tentative answer, helper call keys."""
    from budgetrag.cache.build import GenStore
    cache = repo_path(cfg.cache.out)
    cols = ["qid", "path", "depth", "passage_ids", "scores", "search_query", "tentative_answer", "tentative_logprob",
            "tier"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(cache.glob("*/shard_*.parquet"))],
                   ignore_index=True)
    df = df[df.tier == list(cfg.models.tiers)[0]].drop(columns="tier")
    df = df.rename(columns={"passage_ids": "doc_ids", "scores": "doc_scores", "tentative_answer": "tentative",
                            "tentative_logprob": "tent_logprob"})
    keys = pd.read_parquet(repo_path(cfg.cache.work) / "nodes.parquet", columns=["qid", "path", "key_tentative",
                                                                                 "key_subquery"])
    df = df.merge(keys, on=["qid", "path"], how="left", validate="one_to_one")
    # The query that retrieved a node's last passages. Stage 6 overwrote search_query of every node it
    # expanded with the node's own sub-query (what its children search), so it is the parent's
    # search_query; depth-1 nodes were retrieved with the question.
    from budgetrag.cache import tree
    own = dict(zip(zip(df.qid, df.path), df.search_query))
    qtext = questions(cfg).set_index("qid").question
    df["search_query"] = [None if not p else (qtext[q] if tree.depth(p) == 1 else own[(q, tree.parent(p))])
                          for q, p in zip(df.qid, df.path)]
    if df.key_tentative.isna().any():
        raise SystemExit("cache nodes without a helper key in nodes.parquet")
    gs = GenStore(repo_path(cfg.cache.work) / "gens.sqlite")
    want = list(df.key_tentative) + [k for k in df.key_subquery if isinstance(k, str)]
    g = gs.get(want)
    gs.close()
    df.attrs["n_in"] = dict(zip(g.key, g.n_in))
    return df


def cache_chains(cfg) -> dict:
    """NodeRecord chains of every cached (question, node)."""
    nodes = cache_nodes(cfg)
    hits = hits_for(repo_path(cfg.paths.retrieval_memo), list(nodes.search_query.dropna().unique()),
                    int(cfg.retrieval.topk))
    # root children search the question itself: the cache took those top-10s from Stage 2's
    # retrieval cache, which wins over any later search of the same string in the memo
    rc = pd.read_parquet(repo_path(cfg.paths.retrieval_cache))
    hits.update({qq: [int(x) for x in ids] for qq, ids in zip(rc["query"], rc["doc_ids"])})
    return chains(nodes, hits, nodes.attrs["n_in"])


def cmd_build(cfg) -> None:
    from budgetrag.features import NAMES, Scaler, node_features
    import time
    t0 = time.time()
    qr = question_records(cfg)
    ch = cache_chains(cfg)
    pn, sc = PassageNorm(cfg), scales(cfg)
    keys = list(ch)
    X = np.stack([node_features(qr[q], ch[(q, p)], pn, sc) for q, p in keys])
    feat = pd.DataFrame({"qid": [k[0] for k in keys], "path": [k[1] for k in keys]})
    if not np.isfinite(X).all():
        bad = np.where(~np.isfinite(X).all(0))[0]
        raise SystemExit(f"non-finite features: {[NAMES[j] for j in bad]}")
    split = questions(cfg).set_index("qid").split
    tr = feat.qid.map(split).eq("train_pool").to_numpy()
    scaler = Scaler.fit(X[tr])
    scaler.save(out_dir(cfg) / "scaler.json")
    np.save(out_dir(cfg) / "features_raw.npy", X)
    feat.to_parquet(out_dir(cfg) / "features_index.parquet", index=False)
    # one extra column in every cache shard (raw values; the scaler is applied when loading)
    look = {k: X[i] for i, k in enumerate(keys)}
    n_rows = 0
    for f in sorted(repo_path(cfg.cache.out).glob("*/shard_*.parquet")):
        df = pd.read_parquet(f)
        df["features"] = [look[(q, p)] for q, p in zip(df.qid, df.path)]
        df.to_parquet(f, index=False)
        n_rows += len(df)
    stats = pd.DataFrame({"name": NAMES, "train_mean": scaler.mean, "train_std": scaler.std,
                          "min": X.min(0), "max": X.max(0), "share_nonzero": (X != 0).mean(0)})
    stats.to_csv(out_dir(cfg) / "feature_stats.csv", index=False)
    save_run_config(cfg, out_dir(cfg))
    print(f"{len(keys)} nodes x {X.shape[1]} features, {n_rows} cache rows updated; scaler from {tr.sum()} train-pool "
          f"nodes ({time.time() - t0:.0f} s)")


# ---- live == cache ---------------------------------------------------------------------------

def cmd_check(cfg) -> None:
    """Features of gate nodes built from the live replay (fresh search, fresh helper calls) vs the cache."""
    from budgetrag.cache.build import GenStore
    from budgetrag.eval.answers import extract_answer
    from budgetrag.features import NAMES, node_features
    gw = repo_path(cfg.env.gate.work)
    live = pd.read_parquet(gw / "live_nodes.parquet")
    gs = GenStore(gw / "gens.sqlite")
    g = gs.get(list(live.job_tentative) + [k for k in live.job_subquery if isinstance(k, str)]).set_index("key")
    gs.close()
    live = live[live.job_tentative.isin(g.index)].copy()
    live["tentative"] = [extract_answer(x) for x in g.loc[live.job_tentative, "text"]]
    live["tent_logprob"] = g.loc[live.job_tentative, "mean_logprob"].to_numpy()
    live = live.rename(columns={"job_tentative": "key_tentative", "job_subquery": "key_subquery"})
    n_in = dict(zip(g.index, g.n_in))
    hits = hits_for(gw / "memo.sqlite", list(live.search_query.dropna().unique()), int(cfg.retrieval.topk))
    lch = {}
    for eid, grp in live.groupby("eid"):
        for k, v in chains(grp, hits, n_in).items():
            lch[(eid,) + k] = v
    # Live LLM outputs are re-generated, so a few differ from the cache (Stage 7 gate) and the mean
    # log-probs carry GPU numeric noise. The check: wherever the live inputs equal the cached ones
    # (same passages, hits, answers and token counts; log-prob within logprob_tol; retrieval scores
    # within 1e-6, the memo's rounding), the live path must give the cached features (to 2e-6, the
    # log-prob feature within logprob_tol).
    tol = float(cfg.features.logprob_tol)
    cch = cache_chains(cfg)
    qr, pn, sc = question_records(cfg), PassageNorm(cfg), scales(cfg)
    cached = pd.read_parquet(out_dir(cfg) / "features_index.parquet")
    X = np.load(out_dir(cfg) / "features_raw.npy")
    pos = {(q, p): i for i, (q, p) in enumerate(zip(cached.qid, cached.path))}
    j_lp = NAMES.index("tent_logprob")

    def same_inputs(a, b):
        return len(a) == len(b) and all(
            x.depth == y.depth and x.k == y.k and list(x.doc_ids) == list(y.doc_ids)
            and np.allclose(x.doc_scores, y.doc_scores, atol=1e-6) and list(x.hits[:x.k]) == list(y.hits[:y.k])
            and x.tentative == y.tentative and abs(x.tent_logprob - y.tent_logprob) <= tol
            and x.n_in_tentative == y.n_in_tentative
            and (x is a[-1] or x.n_in_subquery == y.n_in_subquery) for x, y in zip(a, b))

    rows = []
    for (eid, q, p), lc in sorted(lch.items()):
        cc = cch[(q, p)]
        fl, fc = node_features(qr[q], lc, pn, sc), X[pos[(q, p)]]
        d = np.abs(fl.astype(np.float64) - fc)
        d[j_lp] = 0.0 if d[j_lp] <= tol else d[j_lp]
        diff = [NAMES[j] for j in np.where(d > 2e-6)[0]]   # retrieval memos store scores to 6 decimals
        rows.append({"eid": int(eid), "qid": q, "path": p, "depth": len(lc) - 1, "inputs_same": same_inputs(lc, cc),
                     "features_equal": not diff, "differs": diff,
                     "logprob_diff": float(abs(lc[-1].tent_logprob - cc[-1].tent_logprob))})
    res = pd.DataFrame(rows)
    same = res[res.inputs_same]
    rng = np.random.default_rng(int(cfg.env.gate.seed))
    pick = same.iloc[np.sort(rng.choice(len(same), int(cfg.features.check_nodes), replace=False))]
    out = {"live_nodes": len(res), "inputs_same": int(res.inputs_same.sum()),
           "features_equal_given_same_inputs": int(same.features_equal.sum()),
           "sample": {"nodes": len(pick), "equal": int(pick.features_equal.sum()),
                      "by_depth": pick.groupby("depth").features_equal.agg(["sum", "count"]).to_dict("index")},
           "logprob_diff_quantiles": res.logprob_diff.quantile([0.5, 0.9, 0.99, 1.0]).round(6).to_dict(),
           "pass": bool(len(pick) == int(cfg.features.check_nodes) and pick.features_equal.all()
                        and same.features_equal.all()),
           "inputs_differ": res[~res.inputs_same].drop(columns=["inputs_same"]).to_dict("records"),
           "unequal_given_same_inputs": same[~same.features_equal].to_dict("records")}
    (out_dir(cfg) / "check.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "inputs_differ"}, indent=2, default=str))
    print(f"{len(res) - len(same)} live nodes have inputs that differ from the cache (listed in check.json)")


COMMANDS = {"export": cmd_export, "classifier": cmd_classifier, "embed": cmd_embed, "build": cmd_build,
            "check": cmd_check}


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(__doc__)
    cfg = load_config(argv[1:])
    COMMANDS[argv[0]](cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
