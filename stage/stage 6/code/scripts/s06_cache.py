# ====================================================================================================
# Stage 6: Building the outcome cache
# Source: scripts/s06_cache.py (reference copy; the code that runs is the original)
# Role in this stage: Workstation side of the cache build: writes each round's jobs, ingests outputs, runs searches.
# ====================================================================================================

"""Stage 6: the outcome cache (workstation side).

Every cached question gets the full tree (budgetrag.cache.tree: K in {3, 5}, depth 3, 15
nodes); the helper writes a tentative answer at every node and a sub-query at depth 1-2, and
every answer tier answers every node. LLMs run on Kaggle, E5 search on this workstation, so
the stage runs in three rounds, each split into Kaggle sessions by shard:

    python scripts/s06_cache.py round 1     # nodes at depth 0-1, jobs -> kaggle/stage6/r1/
    bash scripts/publish_jobs.sh            # job files -> branch stage6-jobs (Kaggle clones it)
    #   Kaggle: bash kaggle/run_stage6.sh 1 "00 01 02 ..."  (one or more sessions)
    #   unzip each stage6_r1_*.zip into data/stage6/r1/<zip name>/
    python scripts/s06_cache.py round 2     # ingests round 1, retrieves its sub-queries, depth 2
    ...                                     # same for round 3 (depth 3)
    python scripts/s06_cache.py build       # ingests round 3, writes data/cache/, the report

Round r asks the helper about the depth r-1 nodes (round 1 also the root), and the answer
tiers answer those nodes, so tier answers are spread over the rounds.

Every finished call goes into data/stage6/gens.sqlite keyed by (model, prompt, decoding
settings); a job whose key is already there is not run again. The Stage 4 pilot's outputs are
imported first, so its 500 training-pool trees (and parts of the validation trees) are reused.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from budgetrag.cache import tree  # noqa: E402
from budgetrag.cache.build import GenStore, Store, gen_key, retrieve  # noqa: E402
from budgetrag.config import git_hash, load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.eval.answers import extract_query  # noqa: E402
from budgetrag.llm.prompts import fill, load_template, render_chat  # noqa: E402

KINDS = {"tentative": 0, "subquery": 1, "answer": 2}


# ---- setup --------------------------------------------------------------------------------

def tiers(cfg) -> dict:
    """Labels: H = helper (tentative answers, sub-queries), S/M/L = answer tiers."""
    models = {"H": str(cfg.models.helper), **{t: str(m) for t, m in cfg.models.tiers.items()}}
    tp = {"H": 1, **{t: int(v) for t, v in cfg.models.tensor_parallel.items()}}
    return {"models": models, "tp": tp, "order": list(models), "answer": list(cfg.models.tiers)}


def work(cfg) -> Path:
    return repo_path(cfg.cache.work)


def gens(cfg) -> GenStore:
    return GenStore(work(cfg) / "gens.sqlite")


def nodes_path(cfg) -> Path:
    return work(cfg) / "nodes.parquet"


def jobs_dir(cfg, r: int) -> Path:
    return repo_path(cfg.cache.jobs_dir) / f"r{round_tag(cfg, r)}"


def round_tag(cfg, r: int) -> str:
    """Round r's job directory is r<tag> and its Kaggle run `run_stage6.sh <tag>`; Stage 12 prefixes
    the round number (cache.round_prefix) so its jobs sit beside Stage 6's."""
    return f"{cfg.cache.get('round_prefix', '')}{r}"


def questions(cfg) -> pd.DataFrame:
    """Cached questions in run order (validation, training pool, test sets) with shard numbers."""
    q = pd.read_parquet(repo_path(cfg.paths.questions))
    order = {s: i for i, s in enumerate(cfg.cache.splits)}
    q = q[q.split.isin(order)].copy()
    q["_o"] = q.split.map(order)
    q = q.sort_values(["_o", "qid"]).drop(columns="_o").reset_index(drop=True)
    q["shard"] = q.index // int(cfg.cache.shard_size)
    return q


# ---- generations ----------------------------------------------------------------------------

def import_stage4(cfg, gs: GenStore) -> None:
    """Put every Stage 4 call into the store under its key (same prompts -> reused)."""
    st4 = cfg.llm.stage4
    for r in (1, 2, 3):
        jf = repo_path(st4.jobs_dir) / f"stage4_r{r}.jsonl.gz"
        meta = json.loads(jf.with_name(f"stage4_r{r}.meta.json").read_text(encoding="utf-8"))
        keys = {}
        with gzip.open(jf, "rt", encoding="utf-8") as f:
            for line in f:
                j = json.loads(line)
                keys[j["job_id"]] = gen_key(meta["models"][j["tier"]], j["prompt"], j["max_tokens"], j["stop"])
        for t in meta["run_tiers"]:
            of = repo_path(st4.outputs) / f"r{r}" / f"{t}.jsonl"
            if not of.exists():
                continue
            o = pd.read_json(of, lines=True, dtype={"text": str})
            o["key"] = o.job_id.map(keys)
            o["model"] = meta["models"][t]
            n = gs.put(o[o.key.notna()], source=f"stage4_r{r}")
            print(f"    imported stage 4 round {r} {t}: {n} new keys")


def ingest(cfg, r: int, gs: GenStore) -> int:
    """Kaggle outputs of round r (data/stage6/r<r>/<session>/<tier>.jsonl) into the store."""
    meta = json.loads((jobs_dir(cfg, r) / "meta.json").read_text(encoding="utf-8"))
    total = 0
    for f in sorted((work(cfg) / f"r{r}").glob("**/*.jsonl")):
        tier = f.stem
        if tier not in meta["models"]:
            continue
        o = pd.read_json(f, lines=True, dtype={"text": str})
        o = o.rename(columns={"job_id": "key"})
        o["model"] = meta["models"][tier]
        n = gs.put(o, source=f"stage6_r{r}")
        total += n
        print(f"    {f.relative_to(work(cfg))}: {len(o)} rows, {n} new")
    return total


# ---- jobs ---------------------------------------------------------------------------------

def make_job(tok, templates, calls, question: str, node: dict, kind: str, tier: str, model: str, store) -> dict:
    ids = [int(i) for i in node["doc_ids"]]
    if kind == "answer" and not ids:
        tmpl, call = templates["closed"], calls["closed"]          # root: closed-book answer prompt
    else:
        tmpl, call = templates[kind], calls[kind]
    prompt = render_chat(tok, fill(tmpl, question, store.docs(ids) if ids else None))
    key = gen_key(model, prompt, call.max_tokens, call.stop)
    return {"job_id": key, "qid": node["qid"], "shard": int(node["shard"]), "path": node["path"], "kind": kind,
            "tier": tier, "max_tokens": int(call.max_tokens), "stop": list(call.stop), "prompt": prompt}


def node_jobs(cfg, tok, templates, calls, tr, question: str, node: dict, store) -> list[dict]:
    """Jobs for one node; their keys are written into the node (key_tentative, key_S, ...)."""
    out = [make_job(tok, templates, calls, question, node, "tentative", "H", tr["models"]["H"], store)]
    node["key_tentative"] = out[-1]["job_id"]
    if 0 < node["depth"] < int(cfg.cache.max_depth):          # the root searches the question itself
        out.append(make_job(tok, templates, calls, question, node, "subquery", "H", tr["models"]["H"], store))
        node["key_subquery"] = out[-1]["job_id"]
    else:
        node["key_subquery"] = None
    for t in tr["answer"]:
        out.append(make_job(tok, templates, calls, question, node, "answer", t, tr["models"][t], store))
        node[f"key_{t}"] = out[-1]["job_id"]
    return out


def save_nodes(cfg, nodes: list[dict]) -> None:
    df = pd.DataFrame(nodes)
    for c in ("subquery", "subquery_raw", "search_query", "key_subquery"):
        df[c] = df[c].astype(object)
    out = nodes_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)


def write_jobs(cfg, r: int, jobs: list[dict], tr: dict, gs: GenStore, tok) -> None:
    """Drop jobs already in the store and duplicates; one gzipped file per shard + meta."""
    n_all = len(jobs)
    jobs = list({j["job_id"]: j for j in jobs}.values())
    done = gs.has(j["job_id"] for j in jobs)
    jobs = [j for j in jobs if j["job_id"] not in done]
    order = {t: i for i, t in enumerate(tr["order"])}
    jobs.sort(key=lambda j: (j["shard"], order[j["tier"]], KINDS[j["kind"]], j["qid"], j["path"]))
    d = jobs_dir(cfg, r)
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*"):
        f.unlink()
    by_shard = {}
    for j in jobs:
        by_shard.setdefault(j["shard"], []).append(j)
    for s, js in by_shard.items():
        with gzip.open(d / f"shard_{s:02d}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in js)
    counts = pd.Series([j["tier"] for j in jobs]).value_counts().to_dict() if jobs else {}
    meta = {"stage": 6, "round": r, "profile": cfg.profile_name, "prompt_version": cfg.llm.prompt_version,
            "git_hash": git_hash(), "tokenizer": cfg.tokenizer, "n_jobs": len(jobs), "jobs_per_tier": counts,
            "run_tiers": [t for t in tr["order"] if t in counts], "models": tr["models"],
            "tensor_parallel": tr["tp"], "dtype": cfg.models.dtype, "max_model_len": int(cfg.models.max_model_len),
            "seed": int(cfg.llm.seed), "gpu_memory_utilization": float(cfg.llm.gpu_memory_utilization),
            "batch_size": int(cfg.llm.batch_size), "shards": sorted(by_shard)}
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size = sum(f.stat().st_size for f in d.glob("*.gz")) / 1e6
    print(f"round {r}: {n_all} jobs needed, {n_all - len(jobs)} reused or duplicate, {len(jobs)} to run "
          f"{counts} -> {d} ({size:.1f} MB)")
    estimate(cfg, r, jobs, tr, tok)


def estimate(cfg, r: int, jobs: list[dict], tr: dict, tok) -> None:
    """Kaggle session hours per shard: input tokens counted, output tokens and GPU-s per token
    from Stage 4/5 (data/stage5/calls_costed.parquet, the primary price fit)."""
    if not jobs:
        return
    from budgetrag.cost.prices import load_prices
    notes = load_prices(repo_path(cfg.cost.primary)).notes["per_model"]
    calls = pd.read_parquet(repo_path(cfg.cost.outputs) / "calls_costed.parquet", columns=["model", "kind", "n_out"])
    n_out = calls.groupby(["model", "kind"]).n_out.mean()
    df = pd.DataFrame({"shard": [j["shard"] for j in jobs], "tier": [j["tier"] for j in jobs],
                       "kind": [j["kind"] for j in jobs]})
    df["n_in"] = [len(x) for x in tok([j["prompt"] for j in jobs], add_special_tokens=False)["input_ids"]]
    df["model"] = df.tier.map(tr["models"])
    df["n_out"] = [n_out.get((m, k), n_out.xs(k, level="kind").mean()) for m, k in zip(df.model, df.kind)]
    df["gpu_s"] = [(notes[m]["gpu_s_per_1k_in"] * a + notes[m]["gpu_s_per_1k_out"] * b) / 1e3
                   for m, a, b in zip(df.model, df.n_in, df.n_out)]
    size = lambda t: float(tr["models"][t].split("-")[1].rstrip("B"))
    rows = []
    for s, d in df.groupby("shard"):
        wall = d.groupby("tier").gpu_s.sum() / pd.Series(tr["tp"]).reindex(d.tier.unique())
        one = sorted([t for t in wall.index if tr["tp"][t] == 1], key=size, reverse=True)
        qs, w = [0.0, 0.0], [0.0, 0.0]
        for t in one:
            i = w.index(min(w)); w[i] += size(t); qs[i] += wall[t]
        h = (max(qs) + sum(wall[t] for t in wall.index if tr["tp"][t] > 1)) / 3600
        rows.append((s, len(d), h))
    setup = float(cfg.cache.session_setup_h)
    print(f"  estimated Kaggle hours per shard (generation, two-GPU schedule; +{setup} h setup per session):")
    for s, n, h in rows:
        print(f"    shard {s:02d}: {n:6d} jobs  {h:5.2f} h")
    cap, sessions, cur, cur_h = float(cfg.cache.session_cap_h), [], [], 0.0
    for s, _, h in rows:
        if cur and cur_h + h + setup > cap:
            sessions.append((cur, cur_h)); cur, cur_h = [], 0.0
        cur.append(s); cur_h += h
    sessions.append((cur, cur_h))
    tot = sum(h for _, _, h in rows) + setup * len(sessions)
    print(f"  total {tot:.1f} h in {len(sessions)} session(s) of at most {cap} h:")
    for ss, h in sessions:
        print(f"    bash kaggle/run_stage6.sh {round_tag(cfg, r)} \"{' '.join(f'{s:02d}' for s in ss)}\"    # ~{h + setup:.1f} h")
    est = {"round": r, "per_shard_h": {f"{s:02d}": round(h, 3) for s, _, h in rows}, "total_h": round(tot, 2),
           "sessions": [[f"{s:02d}" for s in ss] for ss, _ in sessions]}
    (jobs_dir(cfg, r) / "estimate.json").write_text(json.dumps(est, indent=2), encoding="utf-8")


# ---- rounds -------------------------------------------------------------------------------

def round_1(cfg, tok, templates, calls, tr, store, gs) -> None:
    if not gs.has_source("stage4"):
        print("importing the Stage 4 pilot's calls")
        import_stage4(cfg, gs)
    qs = questions(cfg)
    cache = pd.read_parquet(repo_path(cfg.paths.retrieval_cache))
    cache = cache[cache.retriever == cfg.retrieval.primary].set_index("query")
    nodes, jobs = [], []
    t0 = time.time()
    for row in qs.itertuples():
        hit = cache.loc[row.question]
        ids = [int(i) for i in hit["doc_ids"]]
        sc = dict(zip(ids, map(float, hit["scores"])))
        level = [{"path": "", "doc_ids": []}]
        level += [{"path": tree.child_path("", k), "doc_ids": tree.extend([], ids, k)} for k in cfg.retrieval.K_choices]
        store.ensure(d for n in level for d in n["doc_ids"])
        for n in level:
            n.update(qid=row.qid, split=row.split, shard=row.shard, depth=tree.depth(n["path"]),
                     doc_scores=[sc[d] for d in n["doc_ids"]], subquery=None, subquery_raw=None,
                     search_query=row.question if n["path"] else None)
            jobs += node_jobs(cfg, tok, templates, calls, tr, row.question, n, store)
            nodes.append(n)
    print(f"    {len(nodes)} nodes, {len(jobs)} jobs rendered in {time.time() - t0:.0f} s")
    save_nodes(cfg, nodes)
    write_jobs(cfg, 1, jobs, tr, gs, tok)


def round_n(cfg, r: int, tok, templates, calls, tr, store, gs) -> None:
    print(f"ingesting round {r - 1}")
    ingest(cfg, r - 1, gs)
    nodes = pd.read_parquet(nodes_path(cfg))
    if (nodes.depth >= r).any():
        print(f"    depth {r} nodes already built; rebuilding them")
        nodes = nodes[nodes.depth < r]
    nodes = nodes.to_dict("records")
    frontier = [n for n in nodes if n["depth"] == r - 1]
    got = gs.get(n["key_subquery"] for n in frontier).set_index("key")
    missing = [n for n in frontier if n["key_subquery"] not in got.index]
    if missing:
        shards = sorted({int(n["shard"]) for n in missing})
        raise SystemExit(f"{len(missing)} sub-queries of round {r - 1} are missing (shards {shards}): "
                         f"unzip every stage6_r{r - 1}_*.zip into {work(cfg) / f'r{r - 1}'}/")
    q = questions(cfg).set_index("qid")
    for n in frontier:
        raw = got.at[n["key_subquery"], "text"]
        query = extract_query(raw)
        n["subquery_raw"], n["subquery"] = raw, query
        n["search_query"] = query or q.at[n["qid"], "question"]      # empty sub-query: search the question
    hits, timing = retrieve(cfg, [n["search_query"] for n in frontier])
    new_nodes, jobs = [], []
    for n, h in zip(frontier, hits):
        ids, sc = [d for d, _ in h], dict(h)
        prev = dict(zip([int(i) for i in n["doc_ids"]], map(float, n["doc_scores"])))
        for k in cfg.retrieval.K_choices:
            c = {"qid": n["qid"], "split": n["split"], "shard": n["shard"], "path": tree.child_path(n["path"], k),
                 "depth": r, "doc_ids": tree.extend([int(i) for i in n["doc_ids"]], ids, k), "subquery": None,
                 "subquery_raw": None, "search_query": n["search_query"]}
            c["doc_scores"] = [prev.get(d, sc.get(d)) for d in c["doc_ids"]]
            new_nodes.append(c)
    store.ensure(d for c in new_nodes for d in c["doc_ids"])
    t0 = time.time()
    for c in new_nodes:
        jobs += node_jobs(cfg, tok, templates, calls, tr, q.at[c["qid"], "question"], c, store)
    print(f"    {len(new_nodes)} new nodes, {len(jobs)} jobs rendered in {time.time() - t0:.0f} s")
    save_nodes(cfg, nodes + new_nodes)
    log = work(cfg) / "retrieval_log.json"
    hist = [x for x in (json.loads(log.read_text()) if log.exists() else []) if x["round"] != r]
    log.write_text(json.dumps(hist + [{"round": r, **timing}], indent=2))
    write_jobs(cfg, r, jobs, tr, gs, tok)


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("round", "ingest", "build"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    r = int(rest.pop(0)) if cmd in ("round", "ingest") else 0
    cfg = load_config(rest)
    gs = gens(cfg)
    if cmd == "ingest":
        print(f"{ingest(cfg, r, gs)} new keys; store holds {gs.count()}")
        return
    if cmd == "build":
        from s06_build import build          # noqa: E402  (scripts/ is on sys.path when run as a script)
        return build(cfg, gs)
    if r not in (1, 2, 3):
        raise SystemExit("round must be 1, 2 or 3")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    templates = {kind: load_template(c.prompt, cfg.llm.prompt_version) for kind, c in cfg.llm.calls.items()}
    tr = tiers(cfg)
    store = Store(cfg)
    save_run_config(cfg, work(cfg))
    (round_1 if r == 1 else lambda *a: round_n(cfg, r, *a[1:]))(cfg, tok, templates, cfg.llm.calls, tr, store, gs)


if __name__ == "__main__":
    main(sys.argv[1:])
