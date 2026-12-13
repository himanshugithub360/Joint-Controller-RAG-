# ==================================================================================================
# Stage 14: Evaluation runs and experiments
# Source: scripts/s14_report.py (reference copy; the code that runs is the original)
# Role in this stage: STAGE_14_REPORT.md: E1-E7 tables, summary findings and the 30 decision traces.
# ==================================================================================================

"""Stage 14 report and E7 traces (called by scripts/s14_eval.py report / traces).

Reads data/stage14/eval/rows_<group>.parquet (per-question rows, budgetrag.eval.run) and writes
reports/STAGE_14_REPORT.md and reports/stage14/ (summary tables as CSV, summary.json, traces).

Aggregation. For a method, seed and test set: mean F1 (and EM, cost, ...) at each test budget, and the
AUC of F1 against log2(B_0 / c_ref) over the six test budgets (budgetrag.eval.curves.auc, as in Stages
10-13). Across seeds: mean and standard deviation. Across test sets: the plain mean of the seven sets
("macro"), so Bamboogle (125 questions) counts as much as the others. Confidence intervals and paired
tests are Stage 15's.

Metric definitions used here:
  F1 (as run)   the answer's F1; F1 (hard) also scores an over-budget answer 0; "violated" = over budget
  PGR(b)        RouteLLM's performance gap recovered, with the weak and strong models of this setting:
                (F1 - F1[B9 tier S]) / (F1[B9 tier L] - F1[B9 tier S]) at budget b (B9 = our controller
                with the tier fixed); APGR = mean PGR over the test budgets; L share = answers by tier L
  CPT(x)        L share at the smallest test budget whose PGR reaches x (RouteLLM: calls to the strong
                model needed for x of the gap); "-" if no budget reaches it
  SD            mean searches per question
  OSR           over-search rate (AutoSearch): share of questions whose helper already had a correct
                tentative answer (EM) at an earlier node of the path than the one answered at
                (Stage 6's first_correct_depth label)
  SE            F1 per step: mean F1 / (1 + SD) (AutoSearch's released code has no metric script)
  latency       estimated from the logged calls (budgetrag.eval.run): mean and P95, seconds
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from budgetrag.config import repo_path
from budgetrag.eval.curves import auc

IN_DOMAIN = ("nq", "hotpotqa")
DS_ORDER = ["nq", "hotpotqa", "triviaqa", "popqa", "2wikimultihopqa", "musique", "bamboogle"]
DS_NAME = {"nq": "NQ", "hotpotqa": "HotpotQA", "triviaqa": "TriviaQA", "popqa": "PopQA", "2wikimultihopqa": "2Wiki",
           "musique": "MuSiQue", "bamboogle": "Bamboogle"}
ORDER = ["oracle", "ours", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "B11", "B12"]


def load(od: Path, group: str) -> pd.DataFrame | None:
    f = od / "eval" / f"rows_{group}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def per_seed(df: pd.DataFrame, mults, f1col: str = "f1") -> pd.DataFrame:
    """(method, id, family, seed, dataset) -> AUC over `mults` and per-budget means."""
    d = df[df.budget.isin(mults)]
    g = d.groupby(["method", "id", "family", "seed", "dataset", "budget"], sort=False).agg(
        f1=(f1col, "mean"), em=("em", "mean"), cost=("cost", "mean"), over=("violated", "mean")).reset_index()
    rows = []
    for key, x in g.groupby(["method", "id", "family", "seed", "dataset"], sort=False):
        x = x.sort_values("budget")
        if len(x) != len(mults):
            continue
        rows.append(dict(zip(["method", "id", "family", "seed", "dataset"], key), auc=auc(x.budget, x.f1),
                         **{f"f1@{b:g}": v for b, v in zip(x.budget, x.f1)},
                         **{f"cost@{b:g}": v for b, v in zip(x.budget, x.cost)}, over=float(x.over.mean())))
    return pd.DataFrame(rows)


def macro(ps: pd.DataFrame, datasets) -> pd.DataFrame:
    """Mean over `datasets` per (method, seed), then mean and std over seeds."""
    x = ps[ps.dataset.isin(datasets)]
    n = x.groupby(["method", "id", "family", "seed"]).dataset.nunique()
    m = x.groupby(["method", "id", "family", "seed"]).mean(numeric_only=True)
    m = m[n == len(datasets)].reset_index()
    out = m.groupby(["method", "id", "family"]).agg(auc=("auc", "mean"), auc_std=("auc", "std"), seeds=("seed", "nunique"),
                                                   over=("over", "mean")).reset_index()
    return out


def order_key(mid: str, method: str):
    return (ORDER.index(mid) if mid in ORDER else 99, method)


def fmt(v, std=None, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    s = f"{v:.{d}f}"
    return s + (f" ± {std:.{d}f}" if std is not None and not np.isnan(std) else "")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def first_correct(cfg, splits) -> pd.Series:
    """(qid, path) -> earliest depth with a correct tentative answer on the path (-1 none)."""
    parts = []
    for s in splits:
        for f in sorted((repo_path(cfg.cache.out) / s).glob("shard_*.parquet")):
            parts.append(pd.read_parquet(f, columns=["qid", "path", "first_correct_depth"]).drop_duplicates(["qid", "path"]))
    x = pd.concat(parts, ignore_index=True)
    return x.set_index(["qid", "path"]).first_correct_depth


def efficiency(df: pd.DataFrame, fcd: pd.Series, mults) -> pd.DataFrame:
    d = df[df.budget.isin(mults) & df.path.notna()].copy()
    d["fcd"] = fcd.reindex(pd.MultiIndex.from_arrays([d.qid, d.path])).to_numpy()
    d["over_search"] = (d.fcd >= 0) & (d.depth > d.fcd)
    rows = []
    for (method, mid), x in d.groupby(["method", "id"], sort=False):
        sd = float(x.searches.mean())
        rows.append({"method": method, "id": mid, "F1": x.f1.mean(), "SD": sd, "OSR": x.over_search.mean(),
                     "SE": x.f1.mean() / (1 + sd), "tokens in": x.n_in.mean(), "tokens out": x.n_out.mean(),
                     "calls": x.calls.mean(), "latency mean (s)": x.latency_ms.mean() / 1000,
                     "latency P95 (s)": np.percentile(x.latency_ms, 95) / 1000, "violated": x.violated.mean(),
                     "L share": (x.tier == "L").mean()})
    return pd.DataFrame(rows)


def pgr_table(df: pd.DataFrame, mults) -> pd.DataFrame:
    d = df[df.budget.isin(mults) & df.dataset.notna()]
    g = d.groupby(["method", "id", "dataset", "budget"]).agg(f1=("f1", "mean"), L=("tier", lambda t: (t == "L").mean()))
    g = g.groupby(["method", "id", "budget"]).mean().reset_index()          # macro over test sets (and seeds)
    weak = g[g.method.str.contains("tier fixed to S")].set_index("budget").f1
    strong = g[g.method.str.contains("tier fixed to L")].set_index("budget").f1
    rows = []
    for (method, mid), x in g.groupby(["method", "id"], sort=False):
        x = x.set_index("budget").reindex(mults)
        p = (x.f1 - weak.reindex(mults)) / (strong.reindex(mults) - weak.reindex(mults))
        row = {"method": method, "id": mid, "APGR": float(p.mean())}
        for b in mults:
            row[f"PGR@{b:g}"] = float(p[b])
        for thr in (0.5, 0.8):
            ok = [b for b in mults if p[b] >= thr]
            row[f"CPT({int(thr * 100)}%)"] = float(x.L[ok[0]]) if ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def report(cfg) -> None:
    from s14_eval import EXTRA_MULTS, PPO_VARIANTS, out_dir, test_mults, test_splits
    od = out_dir(cfg)
    rep = repo_path(cfg.paths.reports)
    ro = rep / "stage14"
    ro.mkdir(parents=True, exist_ok=True)
    tm = test_mults(cfg)
    main = load(od, "main")
    if main is None:
        raise SystemExit("run `s14_eval.py test --group=main` first")
    var, ppo, rec = load(od, "variants"), load(od, "ppo"), load(od, "recost")
    datasets = [d for d in DS_ORDER if d in set(main.dataset)]
    summ: dict = {"datasets": datasets, "test_budgets": tm}
    L = ["# Stage 14 report: evaluation on the held-out test sets", ""]
    fz = json.loads((od / "freeze.json").read_text(encoding="utf-8"))
    mm = json.loads((od / "eval" / "manifest_main.json").read_text(encoding="utf-8"))
    nq = main[main.method == "Oracle"].groupby("dataset").qid.nunique()
    L += [f"Seven test sets ({', '.join(f'{DS_NAME[d]} {int(nq[d])}' for d in datasets)} questions; "
          f"{int(nq.sum()):,} in all), six test budgets {', '.join(f'{b:g}' for b in tm)} x c_ref, five seeds for every "
          "trained method. Every number on this page is on test questions that no stage before this one read.", "",
          f"Freeze: code, configs and prompts hashed at {fz['time']} (git {fz['git']['commit'][:7]}, "
          f"sha256 {fz['code']['sha256'][:12]} over {fz['code']['files']} files); every test run checked the hash first "
          f"and recorded the sha256 of each checkpoint it read ({len(mm['checkpoints'])} in the main run).", ""]
    at_summary = len(L)
    F = []                                  # findings, filled below from the same numbers as the tables

    # ---- E1: main table ------------------------------------------------------------------------------
    ps = per_seed(main[main.family != "fixed strategy"], tm)
    ps_hard = per_seed(main[main.family != "fixed strategy"], tm, "f1_hard")
    per_ds = ps.groupby(["method", "id", "dataset"]).auc.mean().unstack()
    mac = macro(ps, datasets).set_index("method")
    mac_h = macro(ps_hard, datasets).set_index("method").auc
    methods = sorted(mac.index[mac.index.map(lambda m: not m.startswith("B12"))],
                     key=lambda m: order_key(mac.loc[m, "id"], m))
    rows = []
    for m in methods:
        r = {"Method": m}
        for d in datasets:
            r[DS_NAME[d]] = fmt(per_ds.loc[(m, mac.loc[m, "id"]), d]) if (m, mac.loc[m, "id"]) in per_ds.index else "-"
        r["Mean AUC"] = fmt(mac.loc[m, "auc"], mac.loc[m, "auc_std"] if mac.loc[m, "seeds"] > 1 else None)
        r["Mean AUC (hard)"] = fmt(mac_h.get(m))
        r["Over budget"] = f"{100 * mac.loc[m, 'over']:.1f}%"
        rows.append(r)
    t1 = pd.DataFrame(rows)
    t1.to_csv(ro / "e1_auc.csv", index=False)
    summ["e1"] = {m: {"auc": float(mac.loc[m, "auc"]), "auc_std": None if mac.loc[m, "seeds"] < 2 else float(mac.loc[m, "auc_std"]),
                      "auc_hard": float(mac_h.get(m, np.nan)), "over": float(mac.loc[m, "over"])} for m in methods}
    ours_auc = mac.loc["Ours (Stage 12 final)", "auc"]
    base = [m for m in methods if mac.loc[m, "family"] == "baseline"]
    best_b = max(base, key=lambda m: mac.loc[m, "auc"])
    L += ["## E1: does joint control win at matched cost?", "",
          "AUC of F1 against log2(B_0 / c_ref) over the six test budgets, per test set (mean of seeds) and the mean "
          "of the seven sets (± standard deviation over the five seeds). \"Hard\" scores an over-budget answer 0. "
          "Baselines B1-B8 use the knob chosen per budget on the training pool (Stage 13's rule).", "",
          md_table(t1), "",
          f"Ours: mean AUC {ours_auc:.3f}; best baseline {best_b} {mac.loc[best_b, 'auc']:.3f} "
          f"(difference {ours_auc - mac.loc[best_b, 'auc']:+.3f}); oracle {mac.loc['Oracle', 'auc']:.3f}.", ""]
    b9l = "B9 ours, tier fixed to L"
    n_better = int((mac.loc[base, "auc"] > ours_auc).sum())
    s13 = json.loads((rep / "stage13" / "summary.json").read_text(encoding="utf-8"))["methods"]
    v_ours = s13["Ours (Stage 12 final)"]["auc"]
    v_best = s13.get(best_b.replace(" (chosen per budget)", ""), {}).get("auc", np.nan)
    F += [f"- **E1, joint control at matched cost: not supported on test.** Our controller's mean AUC over the seven "
          f"test sets is {ours_auc:.3f} ± {mac.loc['Ours (Stage 12 final)', 'auc_std']:.3f} (five seeds); {n_better} of "
          f"the {len(base)} baselines B1-B8 and B11 score higher, the best being {best_b} at {mac.loc[best_b, 'auc']:.3f} "
          f"({ours_auc - mac.loc[best_b, 'auc']:+.3f}). Our own network with the tier fixed to L (B9) reaches "
          f"{mac.loc[b9l, 'auc']:.3f}. On validation the two were tied (ours {v_ours:.3f}, {best_b.split(' (')[0]} "
          f"{v_best:.3f}, Stage 13), so the controller lost {v_ours - ours_auc:.3f} AUC from validation to test against "
          f"{v_best - mac.loc[best_b, 'auc']:.3f} for that baseline. The oracle ({mac.loc['Oracle', 'auc']:.3f}) still "
          f"shows the headroom is there."]

    # per-budget F1 and cost (macro), main methods
    d = main[main.budget.isin(tm) & (main.family != "fixed strategy")]
    g = d.groupby(["method", "id", "dataset", "budget"]).agg(f1=("f1", "mean"), cost=("cost", "mean")).reset_index()
    g = g.groupby(["method", "id", "budget"]).mean(numeric_only=True).reset_index()
    rows = []
    for m in methods:
        x = g[g.method == m].set_index("budget")
        rows.append({"Method": m, **{f"{b:g}": f"{x.f1.get(b, np.nan):.3f} ({x.cost.get(b, np.nan):.2f})" for b in tm}})
    t1b = pd.DataFrame(rows)
    t1b.to_csv(ro / "e1_per_budget.csv", index=False)
    L += ["F1 at each test budget, mean of the seven test sets (mean cost in c_ref in brackets):", "", md_table(t1b), ""]

    # Search-R1 (B12): only the test sets it was run on
    ag = main[main.id == "B12"]
    if not ag.empty:
        ag_ds = [x for x in datasets if x in set(ag.dataset)]
        cmp = main[main.method.isin(["Ours (Stage 12 final)", "Oracle", best_b]) | (main.id == "B12")]
        p2 = per_seed(cmp, tm)
        p2h = per_seed(cmp, tm, "f1_hard")
        a2, a2h = macro(p2, ag_ds).set_index("method"), macro(p2h, ag_ds).set_index("method").auc
        raw = ag.groupby("method").agg(f1=("f1", "mean"), cost=("cost", "mean"), searches=("searches", "mean"))
        rows = []
        for m in a2.index:
            r = {"Method": m, "AUC (as run)": fmt(a2.loc[m, "auc"]), "AUC (hard budget)": fmt(a2h.get(m))}
            if m in raw.index:
                r.update({"F1 unconstrained": fmt(raw.loc[m, "f1"]), "Cost (c_ref)": fmt(raw.loc[m, "cost"], d=2),
                          "Searches": fmt(raw.loc[m, "searches"], d=2)})
            rows.append(r)
        t12 = pd.DataFrame(rows).fillna("-")
        L += [f"B12 Search-R1 (released checkpoints, no budget input; Stage 13 for NQ and HotpotQA, five Kaggle rounds "
              f"in this stage for the other sets) on {len(ag_ds)} test sets. \"As run\" keeps every answer whatever it "
              "cost; \"hard budget\" scores an answer over the budget 0:", "", md_table(t12), ""]
        summ["b12_datasets"] = ag_ds

    # ---- E5: generalisation --------------------------------------------------------------------------
    unseen = [x for x in datasets if x not in IN_DOMAIN]
    a_in, a_un = macro(ps, list(IN_DOMAIN)).set_index("method"), macro(ps, unseen).set_index("method")
    rows = [{"Method": m, "In-domain (NQ, HotpotQA)": fmt(a_in.loc[m, "auc"]), "Unseen (5 sets)": fmt(a_un.loc[m, "auc"]),
             "Gap": fmt(a_un.loc[m, "auc"] - a_in.loc[m, "auc"]),
             "Share of oracle, unseen": f"{a_un.loc[m, 'auc'] / a_un.loc['Oracle', 'auc']:.2f}"} for m in methods]
    t5 = pd.DataFrame(rows)
    t5.to_csv(ro / "e5_generalisation.csv", index=False)
    om = "Ours (Stage 12 final)"
    F += [f"- **E5, generalisation:** ours drops {a_in.loc[om, 'auc'] - a_un.loc[om, 'auc']:.3f} AUC from the two "
          f"training datasets to the five unseen ones, {best_b.split(' (')[0]} drops "
          f"{a_in.loc[best_b, 'auc'] - a_un.loc[best_b, 'auc']:.3f}; ours trails it by "
          f"{a_in.loc[best_b, 'auc'] - a_in.loc[om, 'auc']:.3f} in-domain and {a_un.loc[best_b, 'auc'] - a_un.loc[om, 'auc']:.3f} "
          f"on unseen sets, so the gap is not specific to new domains."]
    L += ["## E5: does it generalise beyond the training datasets?", "",
          "The controller and every learned baseline were trained on NQ and HotpotQA questions only. Mean AUC over "
          "the two in-domain test sets and over the five unseen ones:", "", md_table(t5), ""]

    # ---- E2: one budget-conditioned policy vs one policy per budget, and outside the training range ----
    am = sorted(set(tm + EXTRA_MULTS))
    e2 = main[main.method.isin(["Ours (Stage 12 final)", "Oracle", best_b]) & main.budget.isin(am)]
    if var is not None:
        e2 = pd.concat([e2, var[var.id == "E2"]], ignore_index=True)
    g = e2.groupby(["method", "seed", "dataset", "budget"]).f1.mean().reset_index()
    g = g.groupby(["method", "seed", "budget"]).f1.mean().reset_index()    # macro over test sets
    st = g.groupby(["method", "budget"]).f1.agg(["mean", "std"]).reset_index()
    rows = []
    for m in ["Ours (Stage 12 final)", best_b, "Oracle"]:
        x = st[st.method == m].set_index("budget")
        rows.append({"Method": m + (" (one policy, all budgets)" if m.startswith("Ours") else ""),
                     **{f"{b:g}": fmt(x["mean"].get(b), x["std"].get(b) if m.startswith("Ours") else None) for b in am}})
    if var is not None:
        fb = st[st.method.str.startswith("E2")]
        rows.append({"Method": "One policy per budget (trained at that budget only)",
                     **{f"{b:g}": (fmt(fb[fb.budget == b]["mean"].iloc[0], fb[fb.budget == b]["std"].iloc[0])
                                  if (fb.budget == b).any() else "-") for b in am}})
    t2 = pd.DataFrame(rows)
    t2.to_csv(ro / "e2_budgets.csv", index=False)
    if var is not None and (st.method.str.startswith("E2")).any():
        ob = st[st.method == "Ours (Stage 12 final)"].set_index("budget")["mean"]
        fbm = st[st.method.str.startswith("E2")].groupby("budget")["mean"].mean()
        diff = (ob.reindex(fbm.index) - fbm)
        F += [f"- **E2, one policy for all budgets:** against six policies each trained at one budget, the single "
              f"budget-conditioned policy is {diff.mean():+.3f} F1 on average ({diff.min():+.3f} to {diff.max():+.3f} "
              f"across budgets); outside the training range it keeps working (F1 {ob.get(0.35, np.nan):.3f} at 0.35 and "
              f"{ob.get(16.0, np.nan):.3f} at 16 x c_ref, against {ob.get(0.5, np.nan):.3f} and {ob.get(12.0, np.nan):.3f} at "
              f"the range ends)."]
    L += ["## E2: does one budget-conditioned policy work at every budget?", "",
          f"Mean F1 over the seven test sets at each budget (x c_ref). {', '.join(f'{b:g}' for b in EXTRA_MULTS)} lie "
          "outside the training range U[0.5, 12]; the per-budget policies (Stage 10 recipe with labels at that one "
          "budget, chosen on validation at it) exist only at the six test budgets.", "", md_table(t2), ""]

    # ---- E3: spend by difficulty ------------------------------------------------------------------------
    qm = pd.read_parquet(repo_path(cfg.paths.questions), columns=["qid", "hops"]).set_index("qid").hops
    cls = pd.read_parquet(repo_path(cfg.features.out) / "complexity.parquet").set_index("qid").pred
    ours = main[(main.method == "Ours (Stage 12 final)") & main.budget.isin(tm)].copy()
    orc = main[(main.method == "Oracle") & main.budget.isin(tm)].copy()
    rows = []
    for name, x0 in (("Ours", ours), ("Oracle", orc)):
        mu = x0[x0.dataset == "musique"].assign(group=lambda t: t.qid.map(qm).astype("Int64").astype(str) + "-hop")
        ar = x0.assign(group=lambda t: "class " + t.qid.map(cls).astype(str))
        for gname, x in list(mu.groupby("group")) + list(ar.groupby("group")):
            for b in (2.0, 4.0, 12.0):
                y = x[x.budget == b]
                rows.append({"Policy": name, "Group": gname, "Budget": f"{b:g}", "Questions": y.qid.nunique(),
                             "Searches": f"{y.searches.mean():.2f}", "L share": f"{(y.tier == 'L').mean():.2f}",
                             "Cost (c_ref)": f"{y.cost.mean():.2f}", "F1": f"{y.f1.mean():.3f}"})
    t3 = pd.DataFrame(rows)
    t3.to_csv(ro / "e3_difficulty.csv", index=False)
    o4 = ours[(ours.budget == 4.0) & (ours.dataset == "musique")].assign(h=lambda t: t.qid.map(qm))
    sh = o4.groupby("h").searches.mean()
    oc = ours[ours.budget == 4.0].assign(c=lambda t: t.qid.map(cls)).groupby("c").searches.mean()
    F += [f"- **E3, spend by difficulty: not supported.** At 4 x c_ref our controller searches "
          f"{', '.join(f'{v:.2f}' for v in sh.to_numpy())} times on 2-, 3- and 4-hop MuSiQue questions and "
          f"{', '.join(f'{oc.get(c, np.nan):.2f}' for c in 'ABC')} times on Adaptive-RAG classes A, B, C: its depth "
          f"follows the budget, not the question."]
    L += ["## E3: is spend allocated by difficulty?", "",
          "Our controller (all five seeds) and the oracle, grouped by MuSiQue hop count and by the Adaptive-RAG "
          "class of the question (A no retrieval, B single-step, C multi-step; Stage 8 classifier, all test sets), "
          "at three budgets:", "", md_table(t3), ""]

    # ---- E4: ablations ------------------------------------------------------------------------------------
    abl = [main[main.method == "Ours (Stage 12 final)"]] + [x for x in (var, ppo) if x is not None]
    ab = pd.concat(abl, ignore_index=True)
    ab = ab[ab.id.isin(["ours", "E4"])]
    pa, pah = per_seed(ab, tm), per_seed(ab, tm, "f1_hard")
    ma, mah = macro(pa, datasets).set_index("method"), macro(pah, datasets).set_index("method")
    ref = ma.loc["Ours (Stage 12 final)", "auc"]
    desc = {"E4 no budget": "no budget input (B_t / B_0 and log B_0 / c_ref zeroed)",
            "E4 no query": "no query embedding (64 PCA features zeroed)",
            "E4 no complexity": "no complexity features (4)", "E4 no evidence": "no evidence features (6)",
            "E4 no confidence": "no answer-confidence features (3)", "E4 no progress": "no progress features (5)",
            "E4 separate trunk": "no shared trunk (one trunk per head)",
            "E4 no mask": "no action mask (budget learned from the inputs only)",
            "E4 behaviour cloning only (no Stage 11-12)": "no PPO and no live fine-tuning (Stage 10 BC)",
            "E4 PPO-Lagrangian, Stage 11 (no Stage 12)": "no live fine-tuning (Stage 11)",
            "E4 fixed penalty": PPO_VARIANTS["fixed_penalty"], "E4 scratch": PPO_VARIANTS["scratch"]}
    rows = [{"Variant": "Full controller (Stage 12 final)", "Mean AUC": fmt(ref, ma.loc["Ours (Stage 12 final)", "auc_std"]),
             "Δ AUC": "-", "Mean AUC (hard)": fmt(mah.loc["Ours (Stage 12 final)", "auc"]),
             "Over budget": f"{100 * ma.loc['Ours (Stage 12 final)', 'over']:.1f}%"}]
    for m in desc:
        if m in ma.index:
            rows.append({"Variant": desc[m], "Mean AUC": fmt(ma.loc[m, "auc"], ma.loc[m, "auc_std"]),
                         "Δ AUC": f"{ma.loc[m, 'auc'] - ref:+.3f}", "Mean AUC (hard)": fmt(mah.loc[m, "auc"]),
                         "Over budget": f"{100 * ma.loc[m, 'over']:.1f}%"})
        else:
            rows.append({"Variant": desc[m], "Mean AUC": "not run", "Δ AUC": "-", "Mean AUC (hard)": "-", "Over budget": "-"})
    t4 = pd.DataFrame(rows)
    t4.to_csv(ro / "e4_ablations.csv", index=False)
    summ["e4"] = {m: {"auc": float(ma.loc[m, "auc"]), "auc_hard": float(mah.loc[m, "auc"])} for m in ma.index}
    done = [m for m in desc if m in ma.index]
    if done:
        dd = {m: ma.loc[m, "auc"] - ref for m in done}
        worst, best_ab = min(dd, key=dd.get), max(dd, key=dd.get)
        F += [f"- **E4, ablations:** the largest loss is with {desc[worst].split(' (')[0]} ({dd[worst]:+.3f} AUC); the "
              f"largest gain with {desc[best_ab].split(' (')[0]} ({dd[best_ab]:+.3f}, mean AUC {ma.loc[best_ab, 'auc']:.3f} "
              f"against {mac.loc[best_b, 'auc']:.3f} for {best_b.split(' (')[0]}). "
              f"{sum(abs(v) < 0.005 for v in dd.values())} of {len(dd)} variants are within 0.005 of the full controller."]
    L += ["## E4: which parts matter?", "",
          "Each variant is retrained with the Stage 10 recipe (five seeds, chosen on validation) with one part "
          "removed, except the two PPO variants (Stage 11 recipe) and the two earlier checkpoints. Mean AUC over the "
          "seven test sets; Δ against the full controller. The no-mask variant was chosen on validation by its "
          "hard-budget AUC.", "", md_table(t4), ""]

    # ---- E6: robustness to the price table ---------------------------------------------------------------
    if rec is not None:
        rows = []
        prim = mac["auc"]
        for view, x in rec.groupby("view"):
            pv = macro(per_seed(x, tm), datasets).set_index("method")
            for m in [m for m in methods if m in pv.index]:
                rows.append({"Method": m, "view": view, "auc": pv.loc[m, "auc"]})
        r6 = pd.DataFrame(rows).pivot(index="Method", columns="view", values="auc")
        r6.insert(0, "primary", prim.reindex(r6.index))
        r6 = r6.loc[sorted(r6.index, key=lambda m: order_key(mac.loc[m, "id"], m))]
        r6["rank (primary)"] = r6.primary.rank(ascending=False).astype(int)
        for v in [c for c in r6.columns if c not in ("primary", "rank (primary)")]:
            r6[f"rank ({v})"] = r6[v].rank(ascending=False).astype(int)
        r6.round(3).to_csv(ro / "e6_prices.csv")
        t6 = r6.reset_index().rename(columns={"secondary": "Fireworks size bands", "gpu": "GPU-seconds"})
        for c in t6.columns[1:]:
            if not str(c).startswith("rank"):
                t6[c] = t6[c].map(lambda v: fmt(v))
        L += ["## E6: is it robust to the price table?", "",
              "The same policies re-run with the secondary price table (Fireworks serverless size bands) and with "
              "GPU-seconds x rate as the cost; budgets are multiples of each view's own c_ref, baselines re-choose "
              "their knob per budget on the training pool under that view, our controller is not retrained. Mean AUC "
              "over the seven test sets:", "", md_table(t6), ""]
    L += ["Not run (lite profile): the BM25 retriever (needs a BM25 outcome cache, i.e. Stage 6 rebuilt with a second "
          "index, about 41 Kaggle GPU-hours) and a 72B tier (does not fit two T4s).", ""]

    # ---- efficiency, search behaviour, routing ---------------------------------------------------------
    fcd = first_correct(cfg, test_splits(cfg))
    eff = efficiency(main[main.family != "fixed strategy"], fcd, tm)
    eff = eff.iloc[sorted(range(len(eff)), key=lambda i: order_key(eff.id.iloc[i], eff.method.iloc[i]))]
    eff.round(4).to_csv(ro / "efficiency.csv", index=False)
    e = eff.set_index("method")
    F += [f"- **Efficiency:** per question our controller uses {e.loc[om, 'tokens in']:,.0f} input tokens, "
          f"{e.loc[om, 'calls']:.1f} calls and {e.loc[om, 'latency mean (s)']:.2f} s (P95 {e.loc[om, 'latency P95 (s)']:.2f} s) "
          f"for F1 {e.loc[om, 'F1']:.3f}; {best_b.split(' (')[0]} uses {e.loc[best_b, 'tokens in']:,.0f}, "
          f"{e.loc[best_b, 'calls']:.1f} and {e.loc[best_b, 'latency mean (s)']:.2f} s for {e.loc[best_b, 'F1']:.3f}. "
          f"Ours over-searches on {100 * e.loc[om, 'OSR']:.0f}% of questions (oracle {100 * e.loc['Oracle', 'OSR']:.0f}%)."]
    te = eff.drop(columns="id").copy()
    for c in te.columns[1:]:
        te[c] = te[c].map(lambda v: f"{v:.3f}" if abs(v) < 10 else f"{v:,.0f}")
    pg = pgr_table(main[(main.family != "fixed strategy") & (main.id != "B12")], tm)
    pg = pg.iloc[sorted(range(len(pg)), key=lambda i: order_key(pg.id.iloc[i], pg.method.iloc[i]))]
    pg.round(4).to_csv(ro / "routing_pgr.csv", index=False)
    tp = pg.drop(columns="id").copy()
    for c in tp.columns[1:]:
        tp[c] = tp[c].map(lambda v: fmt(v, d=2))
    L += ["## Efficiency and search behaviour", "",
          "Per question, averaged over the six test budgets, the seven test sets and the seeds. Tokens and calls "
          "count every LLM call on the path (helper and answer); latency is estimated from the logged generation "
          "time of those calls plus 0.254 s per E5 search (budgetrag.eval.run), on the fixed Kaggle 2x T4 setup. "
          "SD, OSR, SE as defined in scripts/s14_report.py.", "", md_table(te), "",
          "## Routing: PGR, APGR and CPT", "",
          "Weak and strong reference: our controller with the tier fixed to S and to L (B9). PGR per budget, APGR = "
          "mean, CPT = L share at the smallest budget reaching 50% / 80% of the gap. B12 is left out: it takes no budget, "
          "so its tier share does not change with the budget.", "", md_table(tp), ""]

    # ---- E7 ------------------------------------------------------------------------------------------------
    tr_f = ro / "traces.md"
    L += ["## E7: decision traces", "",
          f"30 traces of our controller (seed 0, budget 4 x c_ref): 10 easy, 10 hard, 10 failed, with each step's "
          f"action probabilities, search queries, passages and answers: [stage14/traces.md](stage14/traces.md)"
          f"{'' if tr_f.exists() else ' (not written yet: run `s14_eval.py traces`)'}.", ""]

    # ---- done-when ------------------------------------------------------------------------------------------
    have_ppo = ppo is not None and ppo.method.nunique() == len(PPO_VARIANTS)
    b12_all = not ag.empty and set(ag.dataset) >= set(datasets)
    L += ["## Done-when check", "",
          f"- E1 all methods on all test sets and budgets: **{'yes' if b12_all else 'yes, except B12 Search-R1 (2 of 7 test sets)'}**",
          f"- E2 per-budget policies and out-of-range budgets: **{'yes' if var is not None else 'no'}**",
          "- E3 depth and tier by difficulty: **yes**",
          f"- E4 ablations: **{'yes' if var is not None and have_ppo else 'partly (PPO variants pending)' if var is not None else 'no'}**",
          "- E5 in-domain vs unseen: **yes**",
          f"- E6 robustness: **{'prices yes' if rec is not None else 'no'}; BM25 and 72B not run (lite profile)**",
          f"- E7 traces: **{'yes' if tr_f.exists() else 'no'}**", ""]
    L[at_summary:at_summary] = ["## Summary", ""] + F + [""]
    (rep / "STAGE_14_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    (ro / "summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    for f in ["freeze.json"]:
        shutil.copy(od / f, ro / f)
    for f in (od / "eval").glob("manifest_*.json"):
        shutil.copy(f, ro / f.name)
    print(f"wrote {rep / 'STAGE_14_REPORT.md'}")


# ---- E7 traces ------------------------------------------------------------------------------------------

def traces(cfg) -> None:
    import torch
    from budgetrag.controller.variants import load_variant
    from budgetrag.env import load_mask
    from budgetrag.env.arrays import action_names
    from budgetrag.env.sim import VecBudgetRAGEnv
    from s14_eval import arr, c_ref_view, out_dir, test_splits
    od = out_dir(cfg)
    main = load(od, "main")
    rep = repo_path(cfg.paths.reports) / "stage14"
    rep.mkdir(parents=True, exist_ok=True)
    B = 4.0
    ours = main[(main.method == "Ours (Stage 12 final)") & (main.seed == 0) & (main.budget == B)].set_index("qid")
    orc = main[(main.method == "Oracle") & (main.budget == B)].set_index("qid")
    o = orc.reindex(ours.index)               # difficulty from the cheapest correct path (the oracle's)
    easy = ours[(ours.f1 >= 0.999) & (o.f1 >= 0.999) & (o.searches == 0)]
    hard = ours[(ours.f1 >= 0.999) & (o.f1 >= 0.999) & ((o.searches >= 2) | (o.tier == "L"))]
    fail = ours[(ours.f1 <= 0.0) & (o.f1 >= 0.999)]
    rng = np.random.default_rng(7)

    def pick(x, n=10):
        x = x.sort_index()
        per = x.groupby("dataset").head(10)                # spread over test sets
        return per.iloc[rng.permutation(len(per))[:n]].index.tolist()

    chosen = [("easy", q) for q in pick(easy)] + [("hard", q) for q in pick(hard)] + [("failed", q) for q in pick(fail)]
    ck = torch.load(repo_path(cfg.paths.reports) / "stage12" / "final_seed0.pt", map_location="cpu", weights_only=False)
    net = load_variant(ck)
    m, cr = load_mask(cfg, "primary"), c_ref_view(cfg, "primary")
    qmeta = pd.read_parquet(repo_path(cfg.paths.questions), columns=["qid", "question", "answers", "dataset"]).set_index("qid")
    psg = pd.read_parquet(repo_path(cfg.paths.passages)).set_index("doc_id")
    cache = {}
    out, md = [], ["# Stage 14, E7: decision traces", "",
                   f"Our controller (Stage 12 final, seed 0), budget {B:g} x c_ref, test sets. Easy: the oracle's cheapest "
                   "correct answer needs no retrieval; hard: it needs two or more searches or the 7B tier (ours correct "
                   "in both); failed: ours scores F1 0 where the oracle is correct. Each step shows the "
                   "controller's action probabilities after the mask (5 actions), the node's search query, the "
                   "passages it added (title and first 160 characters) and the helper's tentative answer.", ""]
    for kind, qid in chosen:
        split = f"test_{ours.loc[qid, 'dataset']}"
        if split not in cache:
            a = arr(cfg, split, "primary", answers=True)
            rows = pd.concat([pd.read_parquet(f, columns=["qid", "path", "search_query", "passage_ids", "tentative_answer",
                                                          "tentative_logprob"]).drop_duplicates(["qid", "path"])
                              for f in sorted((repo_path(cfg.cache.out) / split).glob("shard_*.parquet"))])
            cache[split] = (a, rows.set_index(["qid", "path"]))
        a, nodes = cache[split]
        qi = int(np.flatnonzero(a.qids == qid)[0])
        env = VecBudgetRAGEnv(a, m, cr, num_envs=1)
        obs, info = env.reset(options={"qidx": [qi], "budget": [B * cr]})
        steps, seen = [], set()
        names = action_names(a.k_choices, a.tiers)
        while not env.all_done():
            n = int(env.node[0])
            with torch.no_grad():
                p = net(torch.as_tensor(obs), torch.as_tensor(info["mask"]))[0].exp().numpy()[0]
            act = int(p.argmax())
            nd = nodes.loc[(qid, a.paths[n])]
            new = [int(x) for x in nd.passage_ids if int(x) not in seen]
            seen.update(new)
            # the query that retrieved this node: the question at depth 1, else the parent's search_query (Stage 6)
            d_n = int(a.depth[n])
            q_in = None if d_n == 0 else (qmeta.loc[qid, "question"] if d_n == 1
                                          else nodes.loc[(qid, a.paths[a.parent[n]])].search_query)
            steps.append({"node": a.paths[n] or "(root)", "depth": d_n, "search_query": q_in,
                          "passages": [{"title": str(psg.loc[x, "title"]).strip('"'), "text": str(psg.loc[x, "text"])[:160]}
                                       for x in new if x in psg.index],
                          "tentative_answer": nd.tentative_answer, "tentative_logprob": float(nd.tentative_logprob),
                          "budget_left": float((env.b0[0] - env.spent[0]) / cr),
                          "probs": {names[j]: round(float(p[j]), 3) for j in range(len(p)) if info["mask"][0, j]},
                          "action": names[act]})
            obs, _, _, _, info = env.step(np.array([act]))
        r = ours.loc[qid]
        tr = {"kind": kind, "qid": qid, "dataset": r.dataset, "question": qmeta.loc[qid, "question"],
              "gold": list(qmeta.loc[qid, "answers"]), "answer": r.answer, "f1": float(r.f1), "tier": r.tier,
              "cost": float(r.cost), "oracle": {"path": orc.loc[qid, "path"], "tier": orc.loc[qid, "tier"],
                                                "answer": orc.loc[qid, "answer"], "cost": float(orc.loc[qid, "cost"])},
              "steps": steps}
        out.append(tr)
        md += [f"## {kind}: {DS_NAME[r.dataset]} `{qid}`", "", f"**Q:** {tr['question']}  ", f"**Gold:** {', '.join(tr['gold'])}  ",
               f"**Answer:** {tr['answer']} (tier {r.tier}, F1 {r.f1:.2f}, cost {r.cost:.2f} c_ref); oracle: "
               f"node `{tr['oracle']['path'] or 'root'}`, tier {tr['oracle']['tier']}, \"{tr['oracle']['answer']}\", "
               f"cost {tr['oracle']['cost']:.2f}", ""]
        for s in steps:
            pr = ", ".join(f"{k} {v:.2f}" for k, v in s["probs"].items())
            md.append(f"- **{s['node']}** (budget left {s['budget_left']:.2f}): tentative \"{s['tentative_answer']}\" "
                      f"(log-prob {s['tentative_logprob']:.2f}) -> **{s['action']}** [{pr}]")
            if s["search_query"]:
                md.append(f"  - reached by searching \"{s['search_query']}\", which added:")
            for p_ in s["passages"]:
                md.append(f"  - {p_['title']}: {p_['text']}...")
        md.append("")
    (rep / "traces.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    (rep / "traces.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {len(out)} traces to {rep / 'traces.md'}")


__all__ = ["report", "traces"]
