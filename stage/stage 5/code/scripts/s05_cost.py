# ====================================================================================================
# Stage 5: Cost model, price table and budgets
# Source: scripts/s05_cost.py (reference copy; the code that runs is the original)
# Role in this stage: Costs every pilot call three ways, sets c_ref and the budgets, writes the report.
# ====================================================================================================

"""Stage 5: cost model, price tables and budgets.

    python scripts/s05_cost.py fit       # primary price table from the Stage 4 batch logs
    python scripts/s05_cost.py report    # costs every pilot call, c_ref, budgets, reports/STAGE_5_REPORT.md

fit: for each model, regress the GPU-seconds of every vLLM batch it ran in Stage 4 on the
batch's input and output tokens (no intercept): gpu_s = a * n_in + b * n_out. At a stated
GPU-hour rate this is a per-token price (USD per 1M tokens = a or b x 1e6 x rate / 3600),
written to configs/prices/primary_<date>.yaml. Why measured: no provider still lists the
lite tiers (Qwen2.5 0.5B, 1.5B, 3B, 7B) together, and size-band prices give 0.5B-3B one price.

report: costs every Stage 4 call three ways (token prices, GPU-seconds x rate, FLOPs; plus
the secondary token prices), computes the step and path costs of the pilot's tree, c_ref,
the training and test budgets, and checks that the budget grid spans the cheapest to the
most expensive path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from budgetrag.cache import tree  # noqa: E402
from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.cost.model import budgets, cost_all_views, retrieval_cost  # noqa: E402
from budgetrag.cost.prices import PriceTable, load_prices, save_prices  # noqa: E402

VIEW_COL = {"primary": "cost_primary", "secondary": "cost_secondary", "gpu": "cost_gpu", "flops": "cost_flops"}
VIEW_NAME = {"primary": "token prices, measured T4 (USD)", "secondary": "token prices, Fireworks bands (USD)",
             "gpu": "GPU-seconds x rate (USD)", "flops": "FLOPs"}


def stage4_dir(cfg) -> Path:
    return repo_path(cfg.llm.stage4.outputs)


def round_meta(cfg, r: int) -> dict:
    return json.loads((repo_path(cfg.llm.stage4.jobs_dir) / f"stage4_r{r}.meta.json").read_text(encoding="utf-8"))


# ---- fit ----------------------------------------------------------------------------------

def batches(cfg) -> pd.DataFrame:
    rows = []
    for r in cfg.cost.fit_rounds:
        for f in sorted((stage4_dir(cfg) / f"r{r}").glob("*.meta.json")):
            m = json.loads(f.read_text(encoding="utf-8"))
            rows += [{"round": r, "model": m["model"], **b} for b in m.get("batches", [])]
    if not rows:
        raise SystemExit(f"no batch logs under {stage4_dir(cfg)}/r*/: unzip the Stage 4 Kaggle outputs first")
    return pd.DataFrame(rows)


def fit(cfg) -> None:
    b = batches(cfg)
    rate = float(cfg.cost.gpu_hour_usd)
    models, notes = {}, {}
    for model, g in b.groupby("model"):
        X = g[["n_in", "n_out"]].to_numpy(float)
        y = g.gpu_s.to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        if (coef <= 0).any():
            raise SystemExit(f"{model}: fitted GPU-seconds per token not positive ({coef}); check the batch logs")
        r2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        models[model] = tuple(float(c) * 1e6 * rate / 3600 for c in coef)
        notes[model] = {"batches": int(len(g)), "gpu_s_per_1k_in": round(float(coef[0]) * 1e3, 5),
                        "gpu_s_per_1k_out": round(float(coef[1]) * 1e3, 5), "r2": round(float(r2), 3),
                        "gpu_s_total": round(float(y.sum()), 1), "gpu_s_fitted": round(float((X @ coef).sum()), 1)}
    date = Path(cfg.cost.primary).stem.split("_")[-1]
    table = PriceTable(name="measured_t4", date=date, retrieval_usd=float(f"{float(cfg.cost.retrieval_s) * rate / 3600:.5g}"),
                       models=models, source=f"Stage 4 vLLM batch logs (Kaggle 2x T4, float16) x "
                                         f"{rate} USD/GPU-hour ({cfg.cost.gpu_hour_source})",
                       notes={"fit": "per model, batch gpu_s = a * n_in + b * n_out, least squares, no intercept",
                              "rounds": list(cfg.cost.fit_rounds), "gpu_hour_usd": rate,
                              "retrieval_s": float(cfg.cost.retrieval_s), "per_model": notes})
    out = repo_path(cfg.cost.primary)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_prices(out, table, header="# Primary price table (USD per 1M tokens), written by scripts/s05_cost.py fit.\n"
                                   "# Measured on Kaggle T4s, priced at a public T4 GPU-hour rate; see notes.")
    for m, (pi, po) in models.items():
        n = notes[m]
        print(f"{m}: in {pi:.4f} out {po:.4f} USD/1M  (R2 {n['r2']}, {n['batches']} batches)")
    print(f"retrieval: {table.retrieval_usd:.4g} USD/query -> {out}")


# ---- report -------------------------------------------------------------------------------

def load_calls(cfg) -> pd.DataFrame:
    """Every Stage 4 call with its model name (tier labels changed meaning at the gate)."""
    df = pd.read_parquet(stage4_dir(cfg) / "pilot.parquet")
    for r in (1, 2, 3):
        models = round_meta(cfg, r)["models"]
        sel = df["round"] == r
        df.loc[sel, "model"] = df.loc[sel, "tier"].map(models)
    return df


def tree_costs(calls: pd.DataFrame, view: str, r_cost: float, answer_models: dict[str, str]) -> dict:
    """Step and path costs of the pilot tree in one view.

    Returns per-question frames: start (root tentative), retrieve steps (parent -> child, with
    depth and K), answer steps (node, tier), and every complete path's total."""
    col = VIEW_COL[view]
    helper = calls[calls.kind != "answer"]
    tent = helper[helper.kind == "tentative"].set_index(["qid", "path"])[col]
    sub = helper[helper.kind == "subquery"].set_index(["qid", "path"])[col]
    inv = {m: t for t, m in answer_models.items()}
    ans = calls[(calls.kind == "answer") & calls.model.isin(inv)].copy()
    ans["tier"] = ans.model.map(inv)

    qids = sorted(set(tent.index.get_level_values(0)))
    paths = sorted(set(tent.index.get_level_values(1)), key=lambda p: (tree.depth(p), p))
    steps, reach = [], {}
    for q in qids:
        reach[(q, "")] = tent.get((q, ""), np.nan)
    for p in paths:
        if not p:
            continue
        par, k = tree.parent(p), int(p.rsplit("-", 1)[-1])
        for q in qids:
            s = (sub.get((q, par), np.nan) if par else 0.0) + r_cost + tent.get((q, p), np.nan)
            steps.append((q, par, p, tree.depth(par), k, s))
            reach[(q, p)] = reach[(q, par)] + s
    steps = pd.DataFrame(steps, columns=["qid", "parent", "path", "depth", "k", "cost"])
    ans["depth"] = ans.path.map(tree.depth)
    ans["reach"] = [reach.get((q, p), np.nan) for q, p in zip(ans.qid, ans.path)]
    ans["total"] = ans.reach + ans[col]
    start = pd.Series({q: reach[(q, "")] for q in qids})
    return {"start": start, "retrieve": steps, "answer": ans[["qid", "path", "depth", "tier", col, "reach", "total"]]
            .rename(columns={col: "cost"})}


def summarise(cfg, calls: pd.DataFrame, primary, secondary) -> dict:
    """c_ref, budgets, coverage checks and mask estimates for every view."""
    c = cfg.cost
    tiers = dict(cfg.models.tiers)
    ref_tier, ref_k = c.ref.tier, str(int(c.ref.k))
    pil = calls[calls.group == "pilot"]
    out = {}
    for view in VIEW_COL:
        r_cost = retrieval_cost(view, primary, secondary, float(c.gpu_hour_usd), float(c.retrieval_s))
        t = tree_costs(pil, view, r_cost, tiers)
        a, st = t["answer"], t["retrieve"]
        # c_ref: one top-K retrieval from the root (retrieval + tentative) + one answer by the ref tier
        step = st[(st.parent == "") & (st.path == ref_k)].set_index("qid").cost
        answer = a[(a.path == ref_k) & (a.tier == ref_tier)].set_index("qid").cost
        c_ref = float((step + answer).mean())
        per_q = a.groupby("qid").total
        cheapest = a[(a.path == "") & (a.tier == "S")].set_index("qid").total       # start + closed-book S
        cheapest_retr = a[(a.depth == 1) & (a.tier == "S")].groupby("qid").total.min()  # cheapest path that retrieves
        priciest = per_q.max()
        g = budgets(c_ref, list(c.train_budget), list(c.test_budgets))
        lo, hi = g["test_usd"][0], g["test_usd"][-1]
        mask = []
        for (d, k), x in st.groupby(["depth", "k"]):
            mask.append({"action": f"RETRIEVE({k})", "depth": int(d), "q": float(x.cost.quantile(c.mask_quantile)),
                         "mean": float(x.cost.mean())})
        for (d, tr), x in a.groupby(["depth", "tier"]):
            mask.append({"action": f"ANSWER({tr})", "depth": int(d), "q": float(x.cost.quantile(c.mask_quantile)),
                         "mean": float(x.cost.mean())})
        out[view] = {
            "retrieval": r_cost, "c_ref": c_ref, "start_mean": float(t["start"].mean()),
            "cheapest_mean": float(cheapest.mean()), "cheapest_max": float(cheapest.max()),
            "cheapest_retrieval_mean": float(cheapest_retr.mean()), "cheapest_retrieval_min": float(cheapest_retr.min()),
            "priciest_mean": float(priciest.mean()), "priciest_p95": float(priciest.quantile(0.95)),
            "priciest_max": float(priciest.max()),
            "lo_affords_cheapest": float((cheapest <= lo).mean()),
            "lo_blocks_retrieval": float((cheapest_retr > lo).mean()),
            "hi_covers_priciest": float((priciest <= hi).mean()),
            "budgets": g, "mask": mask, "n_questions": int(priciest.size),
            "mean_answer": {tr: float(a[a.tier == tr].cost.mean()) for tr in tiers},
            "mean_retrieve_step": {f"depth {d}": float(x.cost.mean()) for d, x in st.groupby("depth")},
        }
    return out


def fmt(x: float, view: str) -> str:
    if view == "flops":
        return f"{x:.3g}"
    return f"{x * 1e6:.2f}"            # micro-USD


def report(cfg) -> None:
    c = cfg.cost
    primary, secondary = load_prices(repo_path(c.primary)), load_prices(repo_path(c.secondary))
    params = {k: float(v) for k, v in c.params.items()}
    calls = load_calls(cfg)
    calls = pd.concat([calls, cost_all_views(calls, primary, secondary, float(c.gpu_hour_usd), params)], axis=1)
    out = repo_path(c.outputs)
    out.mkdir(parents=True, exist_ok=True)
    calls.drop(columns=["text"]).to_parquet(out / "calls_costed.parquet", index=False)

    done = calls[calls.complete]
    costed = {v: int(done[col].notna().sum()) for v, col in VIEW_COL.items()}
    all_costed = all(n == len(done) for n in costed.values())
    s = summarise(cfg, done, primary, secondary)
    P = s["primary"]

    lines = [f"# Stage 5 report ({cfg.profile_name} profile)", "",
             "Cost model, price tables and budgets. Every cost below is computed from logged token counts "
             "(Stage 4, Kaggle T4) and one price file; amounts in micro-USD (1e-6 USD) unless marked.", "",
             "## Price tables", "",
             f"**Primary: `{c.primary}` (measured).** No public provider still lists the lite tiers "
             "(Qwen2.5 0.5B, 1.5B helper, 3B, 7B) together: Alibaba Cloud has retired Qwen2.5 pricing, and the "
             "size-band prices of Fireworks and Together give 0.5B, 1.5B and 3B one price. So the per-token "
             "price is measured: for each model, the GPU-seconds of every vLLM batch it ran in Stage 4 are "
             "regressed on the batch's input and output tokens (least squares, no intercept), and priced at "
             f"{c.gpu_hour_usd} USD per T4 GPU-hour ([Google Cloud on-demand, us-central1]({c.gpu_hour_source})). "
             "This keeps FrugalGPT's linear form, c = p_in n_in + p_out n_out.", "",
             "| Model | Batches | GPU-ms / 1k in | GPU-ms / 1k out | R2 | USD / 1M in | USD / 1M out |",
             "|---|---|---|---|---|---|---|"]
    for m, (pi, po) in primary.models.items():
        n = primary.notes["per_model"][m]
        lines.append(f"| {m.split('/')[-1]} | {n['batches']} | {1e3 * n['gpu_s_per_1k_in']:.0f} | "
                     f"{1e3 * n['gpu_s_per_1k_out']:.0f} | {n['r2']:.3f} | {pi:.4f} | {po:.4f} |")
    lines += ["", "An output token costs 20-34x an input token: prefill runs in parallel, decoding one token at "
              "a time. Batches of 256 prompts, greedy decoding, float16; the 7B model runs on both T4s "
              "(its GPU-seconds count both).", "",
              f"**Secondary: `{c.secondary}`** ([Fireworks serverless, by parameter count]({secondary.source}), "
              "for E6): " + ", ".join(f"{m.split('/')[-1]} {pi:.2f}" for m, (pi, _) in secondary.models.items()) +
              " USD per 1M tokens, input and output alike.", "",
              f"**Retrieval:** one E5 query (encoding + exact search over 21M passages) takes {c.retrieval_s} s "
              f"amortised (Stage 2), priced at the same rate: {primary.retrieval_usd * 1e6:.2f} micro-USD per query "
              "in every USD view. It runs on the workstation CPU, so pricing it at the T4 rate is a stated "
              "simplification; FLOPs count LLM calls only.", "",
              "## Every pilot call, costed", "",
              f"{len(done):,} Stage 4 calls (validation and pilot groups, every model). Calls costed per view: " +
              ", ".join(f"{VIEW_NAME[v]} {n:,}" for v, n in costed.items()) +
              f" -> **{'all costed' if all_costed else 'MISSING COSTS'}**.", "",
              "Step costs follow the plan: a RETRIEVE step pays the sub-query (helper; none at the root, which "
              "searches the question), one retrieval and the tentative answer at the new node (helper). An "
              "ANSWER step pays one tier call. The root's tentative answer is paid once per episode, before the "
              "first action (it is part of the first observation).", "",
              f"Mean cost per step, pilot ({P['n_questions']} training-pool questions, full tree):", "",
              "| View | Start | RETRIEVE, depth 0 | RETRIEVE, depth 1 | RETRIEVE, depth 2 | ANSWER S | ANSWER M | "
              "ANSWER L | c_ref |", "|---|---|---|---|---|---|---|---|---|"]
    for v, x in s.items():
        rs = x["mean_retrieve_step"]
        lines.append(f"| {VIEW_NAME[v]} | {fmt(x['start_mean'], v)} | " +
                     " | ".join(fmt(rs.get(f"depth {d}", np.nan), v) for d in range(3)) + " | " +
                     " | ".join(fmt(x["mean_answer"][t], v) for t in ("S", "M", "L")) + f" | {fmt(x['c_ref'], v)} |")
    lines += ["", "Same costs relative to c_ref (how much the cost structure changes between views):", "",
              "| View | Start | RETRIEVE d0 | RETRIEVE d1 | RETRIEVE d2 | ANSWER S | ANSWER M | ANSWER L |",
              "|---|---|---|---|---|---|---|---|"]
    for v, x in s.items():
        rs, cr = x["mean_retrieve_step"], x["c_ref"]
        lines.append(f"| {VIEW_NAME[v]} | {x['start_mean'] / cr:.2f} | " +
                     " | ".join(f"{rs.get(f'depth {d}', np.nan) / cr:.2f}" for d in range(3)) + " | " +
                     " | ".join(f"{x['mean_answer'][t] / cr:.2f}" for t in ("S", "M", "L")) + " |")

    # budgets
    tb, gb = list(c.train_budget), list(c.test_budgets)
    lo, hi = P["budgets"]["test_usd"][0], P["budgets"]["test_usd"][-1]
    lo_ok = P["cheapest_mean"] <= lo < P["cheapest_retrieval_mean"]
    hi_ok = P["priciest_mean"] <= hi
    lines += ["", "## c_ref and budgets", "",
              f"c_ref = mean cost over the pilot of one top-{c.ref.k} retrieval from the root (retrieval + tentative "
              f"answer) plus one answer by tier {c.ref.tier} ({cfg.models.tiers[c.ref.tier]}): "
              f"**{P['c_ref'] * 1e6:.2f} micro-USD** (primary view).", "",
              f"Training budgets B_0 ~ U[{tb[0]}, {tb[1]}] x c_ref; test grid {{{', '.join(map(str, gb))}}} x c_ref = "
              + ", ".join(f"{b * 1e6:.1f}" for b in P["budgets"]["test_usd"]) + " micro-USD.", "",
              "Checks against the pilot (primary view; a path = start, any retrieves, one answer):", "",
              "| Path | Mean | Range | In c_ref |", "|---|---|---|---|",
              f"| Cheapest: closed-book S answer | {fmt(P['cheapest_mean'], 'primary')} | up to "
              f"{fmt(P['cheapest_max'], 'primary')} | {P['cheapest_mean'] / P['c_ref']:.2f} |",
              f"| Cheapest that retrieves: top-3 + S | {fmt(P['cheapest_retrieval_mean'], 'primary')} | from "
              f"{fmt(P['cheapest_retrieval_min'], 'primary')} | {P['cheapest_retrieval_mean'] / P['c_ref']:.2f} |",
              f"| Most expensive (per question, max over 15 nodes x 3 tiers) | {fmt(P['priciest_mean'], 'primary')} | "
              f"p95 {fmt(P['priciest_p95'], 'primary')}, max {fmt(P['priciest_max'], 'primary')} | "
              f"{P['priciest_mean'] / P['c_ref']:.2f} |", "",
              f"- Low end, {gb[0]} x c_ref = {lo * 1e6:.2f}: affords the closed-book S answer for "
              f"{100 * P['lo_affords_cheapest']:.1f}% of questions and rules out every retrieval for "
              f"{100 * P['lo_blocks_retrieval']:.1f}% -> **{'pass' if lo_ok else 'fail'}** (on the means: "
              "cheapest <= low budget < cheapest retrieval).",
              f"- High end, {gb[-1]} x c_ref = {hi * 1e6:.2f}: covers the most expensive path for "
              f"{100 * P['hi_covers_priciest']:.1f}% of questions -> **{'pass' if hi_ok else 'fail'}** (on the mean).", ""]
    slack = [mlt for mlt in gb if mlt * P["c_ref"] >= P["priciest_max"]]
    if slack:
        lines += [f"Note: test budgets {', '.join(f'{x:g}' for x in slack)} x c_ref are at or above the most "
                  f"expensive path of every pilot question ({P['priciest_max'] / P['c_ref']:.1f} x c_ref), so they "
                  "never bind: there the controller is effectively unconstrained. The plan's rule only adjusts the "
                  "endpoints when a check fails, so the grid is kept; they serve as the unconstrained reference "
                  "points.", ""]
    lines += ["Same checks in the other views (budget multiples are of each view's own c_ref):", "",
              "| View | c_ref | Cheapest / c_ref | Cheapest retrieval / c_ref | Most expensive / c_ref |",
              "|---|---|---|---|---|"]
    for v, x in s.items():
        cr = x["c_ref"]
        lines.append(f"| {VIEW_NAME[v]} | {fmt(cr, v)} | {x['cheapest_mean'] / cr:.2f} | "
                     f"{x['cheapest_retrieval_mean'] / cr:.2f} | {x['priciest_mean'] / cr:.2f} |")

    # mask estimates
    lines += ["", f"## Action-mask estimates (provisional)", "",
              f"The {int(100 * c.mask_quantile)}th percentile of each action's cost by step depth, on the pilot "
              "(primary view, in c_ref). Stage 6 refills this table on the whole training pool; these are the "
              "c-hat values the action mask uses.", "",
              "| Action | Depth 0 | Depth 1 | Depth 2 | Depth 3 |", "|---|---|---|---|---|"]
    m = pd.DataFrame(P["mask"])
    for act, g in m.groupby("action", sort=False):
        byd = g.set_index("depth").q
        lines.append(f"| {act} | " + " | ".join(f"{byd[d] / P['c_ref']:.2f}" if d in byd else "-" for d in range(4)) + " |")

    done_ok = all_costed and lo_ok and hi_ok
    lines += ["", "## Done when", "",
              f"- Every logged pilot call costed three ways (plus the secondary prices): "
              f"**{'yes' if all_costed else 'no'}**.",
              f"- The budget grid spans the cheapest to the most expensive path: **{'yes' if lo_ok and hi_ok else 'no'}**.",
              "", f"Stage 5 is **{'done' if done_ok else 'NOT done'}**.", ""]

    rep = repo_path(cfg.paths.reports)
    (rep / "stage5").mkdir(parents=True, exist_ok=True)
    js = {v: {k: x[k] for k in ("retrieval", "c_ref", "budgets", "mask", "cheapest_mean", "cheapest_retrieval_mean",
                                  "priciest_mean", "priciest_p95")} for v, x in s.items()}
    js["_meta"] = {"primary": c.primary, "secondary": c.secondary, "ref": dict(c.ref), "done": done_ok,
                   "units": "USD except flops"}
    (rep / "stage5" / "budgets.json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    save_run_config(cfg, rep / "stage5")
    (rep / "STAGE_5_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    if not done_ok:
        sys.exit(1)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("fit", "report"):
        raise SystemExit(__doc__)
    cfg = load_config(sys.argv[2:])
    {"fit": fit, "report": report}[sys.argv[1]](cfg)


if __name__ == "__main__":
    main()
