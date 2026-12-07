# ====================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: scripts/s07_gate.py (reference copy; the code that runs is the original)
# Role in this stage: Faithfulness gate: the same episodes in the simulator and live, compared answer by answer.
# ====================================================================================================

"""Stage 7 faithfulness gate: the same episodes in the simulator and live (plan Stage 7, steps 6-7).

500 validation questions x 3 seeded random policies (budget B_0 ~ U[0.5, 12] x c_ref per episode)
are first played in the simulator. Each episode's action sequence is then replayed live: a fresh
E5 search for every RETRIEVE (its own retrieval memo, not Stage 2's or Stage 6's) and every LLM call
run again on Kaggle under its own job id (nothing taken from the Stage 6 gen store), in rounds
like Stage 6 because search runs here and the LLMs on Kaggle:

    python scripts/s07_gate.py plan          # simulate, pick the episodes -> data/stage7/gate/
    python scripts/s07_gate.py round 1       # live search of the questions; root + depth-1 jobs
    bash scripts/publish_jobs.sh             # jobs are under kaggle/stage6/r7g1/
    #   Kaggle: bash kaggle/run_stage6.sh 7g1 "00"; unzip into data/stage7/gate/g1/<zip name>/
    python scripts/s07_gate.py round 2       # ingest g1, live search of sub-queries; depth-2 jobs
    ...                                      # round 3 the same (depth 3)
    python scripts/s07_gate.py compare       # ingest the last round, compare, compare.json

Gate rule: identical answers on at least 99% of episodes and |mean live cost - mean simulated
cost| under 1% of the simulated mean. On failure the comparison names the first difference along
each mismatched path (evidence, helper output, or the tier answer itself).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.cache import tree  # noqa: E402
from budgetrag.cache.build import GenStore, Store  # noqa: E402
from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.env import gate_policies, load_mask, load_split, rollout  # noqa: E402
from budgetrag.eval import metrics  # noqa: E402
from budgetrag.eval.answers import extract_answer, extract_query  # noqa: E402

import s06_cache as s6  # noqa: E402


def gwork(cfg) -> Path:
    d = repo_path(cfg.env.gate.work)
    d.mkdir(parents=True, exist_ok=True)
    return d


def gate_store(cfg) -> GenStore:
    return GenStore(gwork(cfg) / "gens.sqlite")


def c_ref(cfg) -> float:
    b5 = json.loads((repo_path(cfg.paths.reports) / "stage5" / "budgets.json").read_text(encoding="utf-8"))
    return float(b5[str(cfg.env.view)]["c_ref"])


def tag(r: int) -> str:
    return f"7g{r}"                       # job dir kaggle/stage6/r7g<r>, Kaggle: run_stage6.sh 7g<r> "00"


# ---- plan ---------------------------------------------------------------------------------

def cmd_plan(cfg, allow_partial: bool = False) -> None:
    g = cfg.env.gate
    view = str(cfg.env.view)
    frame = None
    if not any((repo_path(cfg.cache.out) / g.split).glob("shard_*.parquet")):
        if not allow_partial:
            raise SystemExit("the gate needs the full Stage 6 cache (pass --partial to dry-run on the stand-in)")
        frame = pd.read_parquet(repo_path(cfg.env.outputs) / "partial_val.parquet")
    a = load_split(cfg, str(g.split), view, keep_answers=True, frame=frame)
    if frame is not None:
        from s07_sim import mask_for
        m = mask_for(cfg, a)
    else:
        m = load_mask(cfg, view)
    cr = c_ref(cfg)
    rng = np.random.default_rng(int(g.seed))
    n = min(int(g.n_questions), len(a.qids))
    qidx = np.sort(rng.choice(len(a.qids), n, replace=False))
    lo, hi = cfg.cost.train_budget
    eps = []
    for pi, pol in enumerate(gate_policies(len(a.k_choices))):
        b0 = rng.uniform(float(lo), float(hi), n) * cr
        r = rollout(a, m, cr, pol, qidx, b0, seed=int(g.seed) + pi)
        for i in range(n):
            node, t = int(r["node"][i]), int(r["tier"][i])
            eps.append({"policy": pol.name, "qid": a.qids[qidx[i]], "budget": float(b0[i]),
                        "actions": r["actions"][i], "path": a.paths[node], "tier": a.tiers[t],
                        "sim_answer": a.answers[qidx[i], node, t], "sim_f1": float(r["f1"][i]),
                        "sim_cost": float(r["cost"][i]), "sim_over": bool(r["over"][i])})
    ep = pd.DataFrame(eps)
    ep.insert(0, "eid", np.arange(len(ep)))
    ep["partial"] = frame is not None
    ep.to_parquet(gwork(cfg) / "episodes.parquet", index=False)
    print(f"{len(ep)} episodes ({n} questions x 3 policies); final depth "
          f"{ep.path.map(tree.depth).value_counts().sort_index().to_dict()}, tiers {ep.tier.value_counts().to_dict()}")


# ---- live rounds --------------------------------------------------------------------------

def live_search(cfg, queries: list[str]) -> list[list[tuple[int, float]]]:
    from budgetrag.retrieval.client import E5Retriever
    wiki = repo_path(cfg.paths.wiki18)
    retr = E5Retriever([wiki / p for p in cfg.paths.index_parts], gwork(cfg) / "memo.sqlite",
                       cfg.models.retriever, store_k=cfg.retrieval.topk)
    hits = retr.retrieve(queries, k=cfg.retrieval.topk,
                         progress=lambda d, t: print(f"    {d / t:6.1%} of index scanned", flush=True) if d == t else None)
    retr.close()
    print(f"    live search: {len(queries)} queries ({len(set(queries))} distinct)")
    return [[(int(d), float(x)) for d, x in h] for h in hits]


def nodes_file(cfg) -> Path:
    return gwork(cfg) / "live_nodes.parquet"


def ingest(cfg, r: int, gs: GenStore) -> int:
    meta = json.loads((s6.jobs_dir(cfg, tag(r)) / "meta.json").read_text(encoding="utf-8"))
    total = 0
    for f in sorted((gwork(cfg) / f"g{r}").glob("**/*.jsonl")):
        if f.stem not in meta["models"]:
            continue
        o = pd.read_json(f, lines=True, dtype={"text": str}).rename(columns={"job_id": "key"})
        o["model"] = meta["models"][f.stem]
        total += gs.put(o, source=f"gate_r{r}")
    print(f"    ingested round {r}: {total} outputs")
    return total


def node_jobs(cfg, tok, templates, tr, store, question: str, node: dict, final_tier: str | None, cont: bool) -> list:
    """Live jobs at one node of one episode: the tentative answer always, the sub-query if the episode
    retrieves again from here (depth >= 1), the answer if the episode answers here."""
    calls = cfg.llm.calls
    node.setdefault("shard", 0)
    want = [("tentative", "H")]
    if cont and node["depth"] > 0:
        want.append(("subquery", "H"))
    if final_tier:
        want.append(("answer", final_tier))
    out = []
    for kind, tier in want:
        j = s6.make_job(tok, templates, calls, question, node, kind, tier, tr["models"][tier], store)
        j["key"] = j["job_id"]                                   # same prompt identity as the cache
        j["job_id"] = f"e{node['eid']}:{tree.node_id(node['path'])}:{kind}:{tier}"
        j["shard"] = 0
        node[f"job_{kind}"] = j["job_id"]
        out.append(j)
    return out


def cmd_round(cfg, r: int) -> None:
    from transformers import AutoTokenizer
    ep = pd.read_parquet(gwork(cfg) / "episodes.parquet")
    q = s6.questions(cfg).set_index("qid")
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    templates = {kind: s6.load_template(c.prompt, cfg.llm.prompt_version) for kind, c in cfg.llm.calls.items()}
    tr = s6.tiers(cfg)
    store = Store(cfg)
    gs = gate_store(cfg)
    ks = [int(k) for k in cfg.retrieval.K_choices]
    nK = len(ks)

    def episode_paths(acts):
        p, out = "", [""]
        for x in acts[:-1]:
            p = tree.child_path(p, ks[x])
            out.append(p)
        return out

    if r == 1:
        nodes = []
    else:
        ingest(cfg, r - 1, gs)
        nodes = pd.read_parquet(nodes_file(cfg)).to_dict("records")
        nodes = [n for n in nodes if n["depth"] < r]
    by = {(n["eid"], n["path"]): n for n in nodes}
    new, jobs = [], []
    # parents at depth r-1 that retrieve again, and what they search
    parents, queries = [], []
    for e in ep.itertuples():
        ps = episode_paths(list(e.actions))
        if len(ps) <= r:
            continue
        if r == 1:
            root = {"eid": e.eid, "qid": e.qid, "path": "", "depth": 0, "doc_ids": [], "doc_scores": [],
                    "search_query": None}
            new.append(root)
            by[(e.eid, "")] = root
            parents.append((e, root))
            queries.append(q.at[e.qid, "question"])
        else:
            par = by[(e.eid, ps[r - 1])]
            raw = gs.get([par["job_subquery"]])
            if raw.empty:
                raise SystemExit(f"sub-query of episode {e.eid} at {ps[r - 1]} missing: unzip round {r - 1} into "
                                 f"{gwork(cfg) / f'g{r - 1}'}/")
            sq = extract_query(raw.text.iloc[0])
            par["subquery_raw"], par["subquery"] = raw.text.iloc[0], sq
            parents.append((e, par))
            queries.append(sq or q.at[e.qid, "question"])
    # episodes that answer at the root are round-1 work too
    if r == 1:
        for e in ep.itertuples():
            if len(e.actions) == 1:
                root = {"eid": e.eid, "qid": e.qid, "path": "", "depth": 0, "doc_ids": [], "doc_scores": [],
                        "search_query": None}
                new.append(root)
                by[(e.eid, "")] = root
    hits = live_search(cfg, queries) if queries else []
    for (e, par), h, sq in zip(parents, hits, queries):
        ps = episode_paths(list(e.actions))
        k = ks[list(e.actions)[r - 1]]
        ids, sc = [d for d, _ in h], dict(h)
        prev = dict(zip([int(i) for i in par["doc_ids"]], map(float, par["doc_scores"])))
        c = {"eid": e.eid, "qid": e.qid, "path": ps[r], "depth": r,
             "doc_ids": tree.extend([int(i) for i in par["doc_ids"]], ids, k), "search_query": sq}
        c["doc_scores"] = [prev.get(d, sc.get(d)) for d in c["doc_ids"]]
        new.append(c)
        by[(e.eid, c["path"])] = c
    store.ensure(d for n in new for d in n["doc_ids"])
    epi = ep.set_index("eid")
    for n in new:
        e = epi.loc[n["eid"]]
        ps = episode_paths(list(e.actions))
        final = n["path"] == ps[-1]
        jobs += node_jobs(cfg, tok, templates, tr, store, q.at[n["qid"], "question"], n,
                          e.tier if final else None, cont=not final)
    allnodes = [x for x in nodes] + new
    df = pd.DataFrame(allnodes)
    for col in ("subquery", "subquery_raw", "search_query", "job_subquery", "job_answer"):
        if col not in df:
            df[col] = None
        df[col] = df[col].astype(object)
    df.to_parquet(nodes_file(cfg), index=False)
    if not jobs:
        print(f"round {r}: no episode reaches depth {r}; nothing to run")
        return
    s6.write_jobs(cfg, tag(r), jobs, tr, gs, tok)
    save_run_config(cfg, gwork(cfg))
    print(f"round {r}: {len(new)} live nodes, {len(jobs)} jobs; publish, then on Kaggle: "
          f"bash kaggle/run_stage6.sh {tag(r)} \"00\" and unzip into {gwork(cfg) / f'g{r}'}/")


# ---- compare ------------------------------------------------------------------------------

def cmd_compare(cfg) -> None:
    from s06_build import VIEWS, _costs
    gs = gate_store(cfg)
    last = max(r for r in (1, 2, 3) if (s6.jobs_dir(cfg, tag(r)) / "meta.json").exists())
    ingest(cfg, last, gs)
    ep = pd.read_parquet(gwork(cfg) / "episodes.parquet")
    nodes = pd.read_parquet(nodes_file(cfg))
    q = s6.questions(cfg).set_index("qid")
    view = str(cfg.env.view)
    vi = VIEWS.index(view)
    jobcols = [c for c in nodes.columns if c.startswith("job_")]
    ids = [x for c in jobcols for x in nodes[c] if isinstance(x, str)]
    g = gs.get(ids).set_index("key")
    missing = set(ids) - set(g.index)
    if missing:
        raise SystemExit(f"{len(missing)} live outputs missing: unzip every round's Kaggle output first")
    cv, rcost = _costs(cfg, g)
    cache_nodes = pd.read_parquet(s6.nodes_path(cfg)).set_index(["qid", "path"])
    cache_gs = s6.gens(cfg)
    ks = [int(k) for k in cfg.retrieval.K_choices]
    byn = nodes.set_index(["eid", "path"])
    rows, causes = [], {}
    m = load_mask(cfg, view) if not ep.partial.any() else None
    for e in ep.itertuples():
        acts = list(e.actions)
        ps, p = [""], ""
        for x in acts[:-1]:
            p = tree.child_path(p, ks[x])
            ps.append(p)
        cost, ev_ok, helper_ok, first_diff, mask_ok = 0.0, True, True, None, True
        for i, path in enumerate(ps):
            n = byn.loc[(e.eid, path)]
            cn = cache_nodes.loc[(e.qid, path)]
            if i > 0:
                cost += rcost[view]
                par = byn.loc[(e.eid, ps[i - 1])]
                if isinstance(par.job_subquery, str):
                    cost += cv.at[par.job_subquery, view]
            cost += cv.at[n.job_tentative, view]
            if list(n.doc_ids) != [int(x) for x in cn.doc_ids]:
                ev_ok = False
                first_diff = first_diff or f"evidence at depth {i}"
            for kind in ("tentative", "subquery"):
                j = getattr(n, f"job_{kind}", None)
                if isinstance(j, str):
                    ck = cn[f"key_{kind}"]
                    ct = cache_gs.get([ck]).text.iloc[0] if isinstance(ck, str) else None
                    if g.at[j, "text"] != ct:
                        helper_ok = False
                        first_diff = first_diff or f"{kind} at depth {i}"
            if m is not None:
                left = e.budget - cost
                want = acts[i]
                if not m.allowed(i, left, int(cfg.cache.max_depth))[want]:
                    mask_ok = False
        last_n = byn.loc[(e.eid, ps[-1])]
        ja = last_n.job_answer
        cost += cv.at[ja, view]
        raw = g.at[ja, "text"]
        ans = extract_answer(raw)
        golds = list(q.at[e.qid, "answers"])
        f1 = metrics.f1(ans, golds)
        ck = cache_nodes.loc[(e.qid, ps[-1])][f"key_{e.tier}"]
        craw = cache_gs.get([ck]).text.iloc[0]
        same = ans == e.sim_answer
        if not same:
            first_diff = first_diff or "tier answer"
            causes[first_diff] = causes.get(first_diff, 0) + 1
        rows.append({"eid": e.eid, "policy": e.policy, "qid": e.qid, "live_answer": ans, "live_f1": f1,
                     "live_cost": cost, "answer_same": same, "f1_same": abs(f1 - e.sim_f1) < 1e-6,   # the simulator holds F1 as float32
                     "raw_same": raw == craw, "evidence_same": ev_ok, "helper_same": helper_ok,
                     "live_mask_ok": mask_ok, "first_diff": first_diff})
    live = pd.DataFrame(rows)
    out = ep.merge(live, on=["eid", "policy", "qid"])
    out.to_parquet(gwork(cfg) / "episodes_live.parquet", index=False)
    gcfg = cfg.env.gate
    res = {"episodes": len(out), "questions": int(out.qid.nunique()),
           "answer_match": float(out.answer_same.mean()), "f1_match": float(out.f1_same.mean()),
           "raw_match": float(out.raw_same.mean()), "evidence_match": float(out.evidence_same.mean()),
           "helper_match": float(out.helper_same.mean()), "live_cost": float(out.live_cost.mean()),
           "sim_cost": float(out.sim_cost.mean()), "live_f1": float(out.live_f1.mean()), "sim_f1": float(out.sim_f1.mean()),
           "live_mask_violations": int((~out.live_mask_ok).sum()), "causes": causes,
           "per_policy": out.groupby("policy").agg(answer_match=("answer_same", "mean"), live_cost=("live_cost", "mean"),
                                                   sim_cost=("sim_cost", "mean")).reset_index().to_dict("records")}
    res["cost_rel_diff"] = abs(res["live_cost"] - res["sim_cost"]) / res["sim_cost"]
    res["pass"] = bool(res["answer_match"] >= float(gcfg.answer_match) and res["cost_rel_diff"] < float(gcfg.cost_tol))
    (gwork(cfg) / "compare.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"answers identical {res['answer_match']:.2%}, cost diff {res['cost_rel_diff']:.3%} -> "
          f"{'PASS' if res['pass'] else 'FAIL'} ({causes})")


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("plan", "round", "compare"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    partial = "--partial" in rest
    rest = [x for x in rest if x != "--partial"]
    r = int(rest.pop(0)) if cmd == "round" else 0
    cfg = load_config(rest)
    if cmd == "plan":
        cmd_plan(cfg, partial)
    elif cmd == "round":
        if r not in (1, 2, 3):
            raise SystemExit("round must be 1, 2 or 3")
        cmd_round(cfg, r)
    else:
        cmd_compare(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
