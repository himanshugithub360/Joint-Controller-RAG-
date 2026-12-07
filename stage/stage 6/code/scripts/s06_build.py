# ====================================================================================================
# Stage 6: Building the outcome cache
# Source: scripts/s06_build.py (reference copy; the code that runs is the original)
# Role in this stage: Assembles the final cache: one row per (question, node, tier) with F1, tokens and costs.
# ====================================================================================================

"""Stage 6, last step: assemble the outcome cache from the nodes and the finished calls.

Called as `python scripts/s06_cache.py build`. Writes data/cache/<split>/shard_XX.parquet with
one row per (question, node, answer tier) (plan Stage 6, step 4), the mask cost table
(Stage 5, step 7) and reports/STAGE_6_REPORT.md.

Row columns:
  qid, split, shard, dataset, path, depth, passage_ids, scores
  search_query        depth 1-2: the query this node's children search (its sub-query, or the
                      question if that is empty); depth 3: the query that retrieved the node;
                      root: none. The query that retrieved a node is its parent's search_query
                      (the question at depth 1). Stage 8 uses that rule.
  subquery            the helper's sub-query written at this node (depth 1-2)
  tentative_answer, tentative_logprob, tentative_em, tentative_f1
  first_correct_depth AutoSearch's label: earliest depth on the path (root .. node) whose
                      tentative answer matches a gold answer (EM); -1 if none
  tier, model, answer, em, f1, n_in, n_out, gpu_s, finish_reason
  cost_<view>         the tier answer call (views: primary, secondary, gpu, flops)
  step_<view>         reaching this node from its parent: sub-query at the parent (none at
                      depth 1), one retrieval, the tentative answer here; root: its tentative
  reach_<view>        cumulative step costs root .. node (what an episode has paid on arrival)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from budgetrag.cache import tree
from budgetrag.cache.build import GenStore
from budgetrag.config import repo_path, save_run_config
from budgetrag.cost.model import cost_all_views, retrieval_cost
from budgetrag.cost.prices import load_prices
from budgetrag.eval import metrics
from budgetrag.eval.answers import extract_answer, extract_query

VIEWS = ("primary", "secondary", "gpu", "flops")


def _costs(cfg, g: pd.DataFrame) -> pd.DataFrame:
    c = cfg.cost
    prim, sec = load_prices(repo_path(c.primary)), load_prices(repo_path(c.secondary))
    v = cost_all_views(g, prim, sec, float(c.gpu_hour_usd), {k: float(x) for k, x in c.params.items()})
    v.columns = [x.replace("cost_", "") for x in v.columns]
    r = {view: retrieval_cost(view, prim, sec, float(c.gpu_hour_usd), float(c.retrieval_s)) for view in VIEWS}
    return v, r


def assemble(cfg, gs: GenStore, tr: dict, nodes: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    keys = list(nodes.key_tentative) + [k for k in nodes.key_subquery if isinstance(k, str)] + \
        [k for t in tr["answer"] for k in nodes[f"key_{t}"]]
    g = gs.get(keys).set_index("key")
    missing = len(set(keys) - set(g.index))
    if missing:
        raise SystemExit(f"{missing} calls are missing from the store: ingest every Kaggle output first")
    cv, rcost = _costs(cfg, g)
    golds = q["answers"].map(list)

    n = nodes.copy()
    t = g.loc[n.key_tentative]
    n["tentative_answer"] = [extract_answer(x) for x in t.text]
    n["tentative_logprob"] = t.mean_logprob.to_numpy()
    gl = n.qid.map(golds)
    n["tentative_em"] = [metrics.exact_match(a, gg) for a, gg in zip(n.tentative_answer, gl)]
    n["tentative_f1"] = [metrics.f1(a, gg) for a, gg in zip(n.tentative_answer, gl)]
    tcost = cv.loc[n.key_tentative].to_numpy()
    sub = n.key_subquery.map(lambda k: k if isinstance(k, str) else None)
    n["subquery"] = [extract_query(g.at[k, "text"]) if k else None for k in sub]
    scost = {k: cv.loc[k].to_numpy() for k in sub if k}

    # step and cumulative costs, first correct depth, walking the tree top-down
    idx = {(a, p): i for i, (a, p) in enumerate(zip(n.qid, n.path))}
    step = np.zeros((len(n), len(VIEWS)))
    reach = np.zeros((len(n), len(VIEWS)))
    first = np.full(len(n), -1)
    rvec = np.array([rcost[v] for v in VIEWS])
    order = np.argsort(n.depth.to_numpy(), kind="stable")
    paths, qids, depths, tem = n.path.to_numpy(), n.qid.to_numpy(), n.depth.to_numpy(), n.tentative_em.to_numpy()
    for i in order:
        p = paths[i]
        if not p:
            step[i] = tcost[i]
            reach[i] = step[i]
            first[i] = 0 if tem[i] else -1
            continue
        j = idx[(qids[i], tree.parent(p))]
        sk = sub.iloc[j]
        step[i] = (scost[sk] if sk else 0.0) + rvec + tcost[i]
        reach[i] = reach[j] + step[i]
        first[i] = first[j] if first[j] >= 0 else (depths[i] if tem[i] else -1)
    for k, v in enumerate(VIEWS):
        n[f"step_{v}"] = step[:, k]
        n[f"reach_{v}"] = reach[:, k]
    n["first_correct_depth"] = first
    n["dataset"] = n.qid.map(q["dataset"])

    rows = []
    for tier in tr["answer"]:
        a = n.copy()
        ga = g.loc[a[f"key_{tier}"]]
        a["tier"], a["model"] = tier, tr["models"][tier]
        a["answer"] = [extract_answer(x) for x in ga.text]
        a["em"] = [metrics.exact_match(x, gg) for x, gg in zip(a.answer, gl)]
        a["f1"] = [metrics.f1(x, gg) for x, gg in zip(a.answer, gl)]
        for c in ("n_in", "n_out", "gpu_s", "finish_reason"):
            a[c] = ga[c].to_numpy()
        ac = cv.loc[a[f"key_{tier}"]]
        for v in VIEWS:
            a[f"cost_{v}"] = ac[v].to_numpy()
        rows.append(a)
    out = pd.concat(rows, ignore_index=True)
    out = out.rename(columns={"doc_ids": "passage_ids", "doc_scores": "scores"})
    cols = ["qid", "split", "shard", "dataset", "path", "depth", "passage_ids", "scores", "search_query", "subquery",
            "tentative_answer", "tentative_logprob", "tentative_em", "tentative_f1", "first_correct_depth", "tier",
            "model", "answer", "em", "f1", "n_in", "n_out", "gpu_s", "finish_reason"] + \
        [f"cost_{v}" for v in VIEWS] + [f"step_{v}" for v in VIEWS] + [f"reach_{v}" for v in VIEWS]
    return out[cols].sort_values(["shard", "qid", "depth", "path", "tier"]).reset_index(drop=True)


def write_cache(cfg, cache: pd.DataFrame) -> list[Path]:
    root = repo_path(cfg.cache.out)
    written = []
    for (split, shard), d in cache.groupby(["split", "shard"]):
        f = root / split / f"shard_{int(shard):02d}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        d.to_parquet(tmp, index=False)
        tmp.replace(f)                       # atomic: a crashed write never leaves a half shard
        written.append(f)
    return written


def mask_table(cfg, cache: pd.DataFrame, split: str = "train_pool") -> list[dict]:
    """95th percentile of each action's cost by step depth (Stage 5, step 7), every view."""
    from budgetrag.env.mask import mask_rows
    return mask_rows(cache[cache.split == split], float(cfg.cost.mask_quantile), VIEWS)


def build(cfg, gs: GenStore) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import s06_cache as s6
    for r in (1, 2, 3):
        if (s6.jobs_dir(cfg, r) / "meta.json").exists():
            s6.ingest(cfg, r, gs)
    tr = s6.tiers(cfg)
    q = s6.questions(cfg).set_index("qid")
    nodes = pd.read_parquet(s6.nodes_path(cfg))
    n_nodes = len(tree.paths(cfg.retrieval.K_choices, int(cfg.cache.max_depth)))
    per_q = nodes.groupby("qid").size()
    if (per_q != n_nodes).any() or len(per_q) != len(q):
        raise SystemExit(f"tree incomplete: {int((per_q != n_nodes).sum())} questions without {n_nodes} nodes, "
                         f"{len(q) - len(per_q)} without nodes: run the remaining rounds")
    cache = assemble(cfg, gs, tr, nodes, q)
    files = write_cache(cfg, cache)
    print(f"wrote {len(cache):,} rows in {len(files)} files under {repo_path(cfg.cache.out)}")
    report(cfg, cache, q, tr, s6)


# ---- report -------------------------------------------------------------------------------

def _f1_table(d: pd.DataFrame, tiers: list[str]) -> list[str]:
    lines = ["| Tier | Depth 0 | Depth 1 | Depth 2 | Depth 3 | Best node |", "|---|---|---|---|---|---|"]
    for t in tiers:
        x = d[d.tier == t]
        byd = x.groupby("depth").f1.mean()
        best = x.groupby("qid").f1.max().mean()
        lines.append(f"| {t} | " + " | ".join(f"{100 * byd.get(k, np.nan):.1f}" for k in range(4)) +
                     f" | {100 * best:.1f} |")
    return lines


def report(cfg, cache: pd.DataFrame, q: pd.DataFrame, tr: dict, s6) -> None:
    tiers = tr["answer"]
    lines = [f"# Stage 6 report ({cfg.profile_name} profile)", "",
             "The outcome cache: for every question of the cached splits, the full decision tree (K in "
             f"{{{', '.join(map(str, cfg.retrieval.K_choices))}}}, depth {cfg.cache.max_depth}, 15 nodes), a tentative "
             f"answer and sub-query by the helper ({tr['models']['H']}) at every node, and an answer by every tier "
             "(" + ", ".join(f"{t} = {tr['models'][t]}" for t in tiers) + f") at every node. Greedy decoding, prompts "
             f"{cfg.llm.prompt_version}, E5 top-{cfg.retrieval.topk} per search.", ""]

    # completeness
    rows_q = cache.groupby("qid").size()
    want = 15 * len(tiers)
    complete = bool((rows_q == want).all()) and len(rows_q) == len(q)
    by_split = cache.groupby("split").agg(questions=("qid", "nunique"), rows=("qid", "size"))
    lines += ["## Completeness", "", "| Split | Questions | Rows | Rows per question |", "|---|---|---|---|"]
    for sp in cfg.cache.splits:
        if sp in by_split.index:
            r = by_split.loc[sp]
            lines.append(f"| {sp} | {int(r.questions):,} | {int(r.rows):,} | {r.rows / r.questions:.0f} |")
    lines += ["", f"Every question has {want} tier rows (15 nodes x {len(tiers)} tiers): "
              f"**{'yes' if complete else 'NO'}** ({int((rows_q == want).sum()):,} of {len(q):,}).", ""]

    # how it was run
    gens = s6.gens(cfg)
    src = pd.read_sql("SELECT source, COUNT(*) n, SUM(gpu_s) g FROM gens GROUP BY source", gens.db)
    lines += ["## Runs", "", "| Source | Calls | GPU-hours |", "|---|---|---|"]
    lines += [f"| {r.source} | {int(r.n):,} | {r.g / 3600:.1f} |" for r in src.itertuples()]
    log = s6.work(cfg) / "retrieval_log.json"
    if log.exists():
        lines += ["", "Workstation E5 retrieval between rounds: " + "; ".join(
            f"round {x['round']}: {x['queries']:,} sub-queries, {x['new']:,} new, {x['seconds'] / 60:.0f} min"
            for x in json.loads(log.read_text())) + "."]
    lines.append("")

    # F1
    lines += ["## Answer F1 by depth (%)", "", "Mean over all nodes of a depth; \"Best node\" = mean over questions of "
              "the best F1 among the 15 nodes (an upper bound for that tier).", ""]
    for name, sel in (("Validation", cache.split == "val"), ("Training pool", cache.split == "train_pool"),
                      ("Test (all sets)", cache.split.str.startswith("test_"))):
        if sel.any():
            lines += [f"**{name}**", ""] + _f1_table(cache[sel], tiers) + [""]
    test = cache[cache.split.str.startswith("test_")]
    if len(test):
        lines += ["Test sets, top-3 single step (node 3) / best node, F1 %:", "",
                  "| Dataset | " + " | ".join(f"{t} node 3 | {t} best" for t in tiers) + " |",
                  "|---|" + "---|" * (2 * len(tiers))]
        for ds, d in test.groupby("dataset"):
            cells = []
            for t in tiers:
                x = d[d.tier == t]
                cells += [f"{100 * x[x.path == '3'].f1.mean():.1f}", f"{100 * x.groupby('qid').f1.max().mean():.1f}"]
            lines.append(f"| {ds} | " + " | ".join(cells) + " |")
        lines.append("")
    oracle = cache.groupby("qid").f1.max()
    lines += [f"Any tier, any node (oracle upper bound, all cached questions): F1 {100 * oracle.mean():.1f}%.", ""]

    # sub-queries
    nodes = cache.drop_duplicates(["qid", "path"])
    sq = nodes[nodes.subquery.notna()]
    qtext = sq.qid.map(q["question"])
    same = (sq.subquery.map(metrics.normalize_answer) == qtext.map(metrics.normalize_answer)).mean()
    empty = (sq.subquery.fillna("") == "").mean()
    kid = nodes[nodes.depth >= 2]
    added = nodes.assign(n=nodes.passage_ids.map(len))
    lens = added.set_index(["qid", "path"]).n
    gain = [lens[(a, p)] - lens[(a, tree.parent(p))] for a, p in zip(kid.qid, kid.path)]
    k = kid.path.str[-1].astype(int).to_numpy()
    short = float(np.mean(np.array(gain) < k))
    lines += ["## Sub-queries", "",
              f"{len(sq):,} helper sub-queries: {100 * same:.1f}% repeat the question (after normalisation), "
              f"{100 * empty:.1f}% empty (then the question is searched). At depth 2-3, {100 * short:.1f}% of "
              "retrievals add fewer than K new passages (the top 10 overlap the evidence).", ""]

    # pilot comparison
    pil = pd.read_parquet(repo_path(cfg.cost.outputs) / "calls_costed.parquet",
                          columns=["qid", "group", "path", "kind", "model", "f1"])
    pil = pil[(pil.group == "pilot") & (pil.kind == "answer")]
    tp = cache[(cache.split == "train_pool") & ~cache.qid.isin(set(pil.qid))]
    checks, rows = [], []
    for t in tiers:
        m = tr["models"][t]
        for dep in range(4):
            # a question's nodes at one depth are correlated (shared question, nested evidence), so the unit of
            # sampling is the question: compare per-question means, not rows (rows understate the SE ~2x)
            a = tp[(tp.tier == t) & (tp.depth == dep)].groupby("qid").f1.mean()
            sel = pil[(pil.model == m) & (pil.path.map(tree.depth) == dep)]
            b = sel.groupby("qid").f1.mean()
            if len(a) and len(b):
                se = np.sqrt(a.var() / len(a) + b.var() / len(b))
                ok = abs(a.mean() - b.mean()) <= 2 * se
                checks.append(ok)
                rows.append(f"| {t} | {dep} | {100 * b.mean():.1f} | {100 * a.mean():.1f} | {100 * 2 * se:.1f} | "
                            f"{'yes' if ok else 'no'} |")
    match = len(checks) > 0 and sum(checks) >= len(checks) - 1
    lines += ["## Match with the Stage 4 pilot", "",
              "Mean F1 (%) by tier and depth: the 500 pilot questions (Stage 4) against the rest of the training pool "
              "(same split, disjoint questions). Within noise = difference at most 2 standard errors, with the "
              "question as the sampling unit (per-question mean F1 at that depth).", "",
              "| Tier | Depth | Pilot | Rest of training pool | 2 SE | Within noise |", "|---|---|---|---|---|---|"] + rows
    lines += ["", f"{sum(checks)} of {len(checks)} within noise (rule: all but at most one, as 2 SE is a ~95% band) "
              f"-> **{'match' if match else 'NO match'}**. The cells share the same 500 questions, so they are not "
              "independent tests: a pilot sample that is slightly harder shows up in every depth >= 1 cell at once.", ""]
    inv = {v: k for k, v in tr["models"].items()}
    same = pil.assign(tier=pil.model.map(inv)).dropna(subset=["tier"]).merge(
        cache[["qid", "path", "tier", "f1"]], on=["qid", "path", "tier"], suffixes=("_pilot", "_cache"))
    diff = int(((same.f1_pilot - same.f1_cache).abs() > 1e-9).sum())
    lines += [f"Row-level reproduction: {len(same):,} pilot answer rows (tiers S, M, L) are also in the cache; "
              f"{len(same) - diff:,} have the same F1 and {diff:,} differ (the cache regenerated a few calls whose "
              "prompt keys did not match Stage 4's; greedy vLLM output can change with batch composition).", ""]

    # mask table
    mt = mask_table(cfg, cache)
    b5 = json.loads((repo_path(cfg.paths.reports) / "stage5" / "budgets.json").read_text(encoding="utf-8"))
    cref = b5["primary"]["c_ref"]
    m = pd.DataFrame([x for x in mt if x["view"] == "primary"])
    lines += ["## Action-mask cost estimates", "",
              f"{int(100 * cfg.cost.mask_quantile)}th percentile of each action's cost by step depth over the training "
              f"pool (primary prices, in c_ref = {cref * 1e6:.2f} micro-USD). Every view is in "
              "`reports/stage6/mask_costs.json`.", "", "| Action | Depth 0 | Depth 1 | Depth 2 | Depth 3 |",
              "|---|---|---|---|---|"]
    for act, gr in m.groupby("action", sort=False):
        byd = gr.set_index("depth").q
        lines.append(f"| {act} | " + " | ".join(f"{byd[d] / cref:.2f}" if d in byd else "-" for d in range(4)) + " |")
    rep = repo_path(cfg.paths.reports)
    (rep / "stage6").mkdir(parents=True, exist_ok=True)
    (rep / "stage6" / "mask_costs.json").write_text(json.dumps({"c_ref_primary": cref, "quantile": cfg.cost.mask_quantile,
                                                                 "table": mt}, indent=2), encoding="utf-8")
    stats = cache.groupby(["split", "tier", "depth"]).agg(rows=("f1", "size"), f1=("f1", "mean"), em=("em", "mean"),
                                                         cost_primary=("cost_primary", "mean")).reset_index()
    stats.to_csv(rep / "stage6" / "cache_stats.csv", index=False)
    save_run_config(cfg, rep / "stage6")

    done = complete and match
    lines += ["", "## Done when", "", f"- Every question in every split has {want} tier rows: **{'yes' if complete else 'no'}**.",
              f"- The statistics match the Stage 4 pilot within noise: **{'yes' if match else 'no'}**.", "",
              f"Stage 6 is **{'done' if done else 'NOT done'}**.", ""]
    (rep / "STAGE_6_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    if not done:
        sys.exit(1)
