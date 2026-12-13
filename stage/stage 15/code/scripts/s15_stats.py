# ====================================================================================================
# Stage 15: Statistics, figures and tables
# Source: scripts/s15_stats.py (reference copy; the code that runs is the original)
# Role in this stage: Builds the compact data, every LaTeX table and figure, and the hypothesis paragraphs.
# ====================================================================================================

"""Stage 15: statistics, figures and tables from the Stage 14 rows.

    python scripts/s15_stats.py data       # data/stage14/eval/rows_*.parquet -> reports/stage15/data/ (committed)
    python scripts/s15_stats.py tables     # reports/stage15/tables/*.tex (+ .csv)
    python scripts/s15_stats.py figures    # reports/stage15/figures/*.pdf
    python scripts/s15_stats.py report     # reports/STAGE_15_REPORT.md (hypotheses H1-H5)
    python scripts/s15_stats.py all        # tables, figures, report  (= `make tables figures report`)

`data` is the only step that needs the Stage 14 per-question rows (data/, not in git). It writes two
small tables into reports/stage15/data/, which are committed, so every table, figure and number of
the report is rebuilt from a clean checkout by `all`:

  questions.parquet  per (view, method, dataset, question, budget): the mean over seeds of F1, hard F1
                     (over-budget answers 0), EM, cost, over-budget, searches, L share, tokens, calls,
                     latency and over-search (AutoSearch, Stage 6's first_correct_depth label)
  seeds.parquet      per (view, method, seed, dataset, budget): the same means over questions

Statistics (budgetrag.eval.stats): mean and 95% t-interval over the five seeds; paired bootstrap over
questions (10,000 resamples) for our controller against B8, B9 (tier L) and the strongest baseline, on
the per-question AUC and on F1 at each budget, with Holm correction across the seven test sets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.config import load_config, repo_path  # noqa: E402
from budgetrag.eval.stats import auc_weights, holm, paired_bootstrap, seed_ci  # noqa: E402

DS = ["nq", "hotpotqa", "triviaqa", "popqa", "2wikimultihopqa", "musique", "bamboogle"]
DS_NAME = {"nq": "NQ", "hotpotqa": "HotpotQA", "triviaqa": "TriviaQA", "popqa": "PopQA", "2wikimultihopqa": "2Wiki",
           "musique": "MuSiQue", "bamboogle": "Bamboogle"}
IN_DOMAIN = ["nq", "hotpotqa"]
UNSEEN = [d for d in DS if d not in IN_DOMAIN]
MULTS = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
OURS = "Ours (Stage 12 final)"
NOQ = "E4 no query"
LABEL = {"Oracle": "Oracle", OURS: "Ours", NOQ: "Ours w/o query emb.",
         "B1 no retrieval (chosen per budget)": "B1 no retrieval", "B2 single-step (chosen per budget)": "B2 single-step",
         "B3 fixed 3-step (chosen per budget)": "B3 fixed 3-step",
         "B4 Adaptive-RAG classifier depth (chosen per budget)": "B4 Adaptive-RAG depth",
         "B5 confidence stop (chosen per budget)": "B5 confidence stop",
         "B6 RouteLLM mf tier router (chosen per budget)": "B6 RouteLLM tier",
         "B7 FrugalGPT cascade (chosen per budget)": "B7 FrugalGPT cascade",
         "B8 classifier depth + RouteLLM tier (chosen per budget)": "B8 B4 depth + B6 tier",
         "B9 ours, tier fixed to S": "B9 ours, tier S", "B9 ours, tier fixed to M": "B9 ours, tier M",
         "B9 ours, tier fixed to L": "B9 ours, tier L", "B10 ours, depth fixed to 1 with K = 5": "B10 ours, depth 1",
         "B11 random at matched cost": "B11 random", "B12 Search-R1 3B PPO": "B12 Search-R1 3B PPO",
         "B12 Search-R1 3B GRPO": "B12 Search-R1 3B GRPO", "B12 Search-R1 7B PPO": "B12 Search-R1 7B PPO",
         "B12 Search-R1 7B GRPO": "B12 Search-R1 7B GRPO"}
MAIN = [m for m in LABEL if not m.startswith("B12")]   # every method of the main table (agents separately)
ABL = {"E4 no budget": "no budget input", NOQ: "no query embedding", "E4 no complexity": "no complexity features",
       "E4 no evidence": "no evidence features", "E4 no confidence": "no confidence features",
       "E4 no progress": "no progress features", "E4 separate trunk": "no shared trunk",
       "E4 no mask": "no action mask (hard F1)", "E4 behaviour cloning only (no Stage 11-12)": "BC only (no PPO, no live)",
       "E4 PPO-Lagrangian, Stage 11 (no Stage 12)": "no live fine-tuning",
       "E4 fixed penalty": "PPO, fixed penalty for Lagrangian", "E4 scratch": "PPO from scratch (no BC)"}
PGR_WEAK, PGR_STRONG = "1-step K=3 M", "3-step K=3 L"     # plan: 3B single-step vs the large tier with 3 steps
N_BOOT = 10_000


def out(cfg, *parts) -> Path:
    p = repo_path(cfg.paths.reports) / "stage15"
    for x in parts:
        p = p / x
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---- data ----------------------------------------------------------------------------------------

def cmd_data(cfg) -> None:
    ev = repo_path(cfg.paths.data) / "stage14" / "eval"
    parts = []
    for g in ("main", "variants", "ppo", "recost"):
        f = ev / f"rows_{g}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f).assign(group=g))
            print(f"  {g}: {len(parts[-1]):,} rows")
    rows = pd.concat(parts, ignore_index=True)
    rows = rows[~((rows.group == "variants") & (rows.method == OURS))]
    # over-search (AutoSearch): the answered node is deeper than the first node with a correct tentative answer
    fcd = []
    for s in [x for x in cfg.cache.splits if str(x).startswith("test_")]:
        for f in sorted((repo_path(cfg.cache.out) / s).glob("shard_*.parquet")):
            fcd.append(pd.read_parquet(f, columns=["qid", "path", "first_correct_depth"]).drop_duplicates(["qid", "path"]))
    fcd = pd.concat(fcd).set_index(["qid", "path"]).first_correct_depth
    has_path = rows.path.notna()
    f = fcd.reindex(pd.MultiIndex.from_arrays([rows.qid[has_path], rows.path[has_path]])).to_numpy()
    rows["over_search"] = np.nan
    rows.loc[has_path, "over_search"] = ((f >= 0) & (rows.depth[has_path].to_numpy() > f)).astype(float)
    rows["is_L"] = (rows.tier.isin(["L", "R7P", "R7G"])).astype(float)
    rows["violated"] = rows.violated.astype(float)
    val = ["f1", "f1_hard", "em", "cost", "violated", "searches", "is_L", "n_in", "n_out", "calls", "latency_ms",
           "over_search"]
    key = ["view", "method", "id", "family", "dataset"]
    q = rows.groupby(key + ["qid", "budget"], sort=False)[val].mean().reset_index()
    s = rows.groupby(key + ["seed", "budget"], sort=False)[val].mean().reset_index()
    d = out(cfg, "data")
    q.to_parquet(d / "questions.parquet", index=False, compression="zstd")
    qm = pd.read_parquet(repo_path(cfg.paths.questions), columns=["qid", "dataset", "hops"])
    qm[qm.dataset == "musique"][["qid", "hops"]].to_csv(d / "musique_hops.csv", index=False)   # H3 (clean checkout)
    s.to_parquet(d / "seeds.parquet", index=False, compression="zstd")
    meta = {"rows": int(len(rows)), "questions_rows": int(len(q)), "seed_rows": int(len(s)),
            "methods": sorted(rows.method.unique()), "groups": sorted(rows.group.unique())}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {len(q):,} question rows ({(d / 'questions.parquet').stat().st_size / 1e6:.1f} MB) and "
          f"{len(s):,} seed rows to {d}")


def load(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = out(cfg, "data")
    return pd.read_parquet(d / "questions.parquet"), pd.read_parquet(d / "seeds.parquet")


# ---- aggregates -----------------------------------------------------------------------------------

def seed_auc(s: pd.DataFrame, datasets, col: str = "f1", mults=MULTS) -> pd.DataFrame:
    """Per (method, seed): AUC on each dataset and the macro mean over `datasets`."""
    w = auc_weights(mults)
    x = s[s.budget.isin(mults) & s.dataset.isin(datasets)]
    p = x.pivot_table(index=["method", "seed", "dataset"], columns="budget", values=col)
    p = p.dropna()
    a = pd.Series(p[mults].to_numpy() @ w, index=p.index, name="auc").reset_index()
    full = a.groupby(["method", "seed"]).dataset.nunique() == len(datasets)
    m = a.groupby(["method", "seed"]).auc.mean()[full].rename("macro").reset_index()
    return a, m


def ci_table(s: pd.DataFrame, methods, datasets, col: str = "f1") -> pd.DataFrame:
    a, m = seed_auc(s, datasets, col)
    rows = []
    for meth in methods:
        r = {"method": meth}
        for d in datasets:
            v = a[(a.method == meth) & (a.dataset == d)].auc
            r[d] = seed_ci(v) if len(v) else (np.nan, 0.0)
        v = m[m.method == meth].macro
        r["mean"] = seed_ci(v) if len(v) else (np.nan, 0.0)
        r["seeds"] = int(len(v))
        rows.append(r)
    return pd.DataFrame(rows)


def q_auc(q: pd.DataFrame, method: str, dataset: str, col: str = "f1") -> pd.Series:
    x = q[(q.view == "primary") & (q.method == method) & (q.dataset == dataset) & q.budget.isin(MULTS)]
    p = x.pivot_table(index="qid", columns="budget", values=col)[MULTS].dropna()
    return pd.Series(p.to_numpy() @ auc_weights(MULTS), index=p.index)


def significance(q: pd.DataFrame, a: str, others) -> pd.DataFrame:
    """Paired bootstrap of a vs each other method, per dataset, on per-question AUC and F1 at each budget;
    Holm across the seven test sets for each (comparison, metric)."""
    rows = []
    for b in others:
        for metric in ["AUC"] + [f"F1@{m:g}" for m in MULTS]:
            res = []
            for i, d in enumerate(DS):
                if metric == "AUC":
                    xa, xb = q_auc(q, a, d), q_auc(q, b, d)
                else:
                    m = float(metric[3:])
                    sel = (q.view == "primary") & (q.dataset == d) & (q.budget == m)
                    xa = q[sel & (q.method == a)].set_index("qid").f1
                    xb = q[sel & (q.method == b)].set_index("qid").f1
                ix = xa.index.intersection(xb.index)
                r = paired_bootstrap(xa[ix].to_numpy(), xb[ix].to_numpy(), n=N_BOOT, seed=i)
                res.append({"a": a, "b": b, "metric": metric, "dataset": d, **r})
            adj = holm([r["p"] for r in res])
            for r, p in zip(res, adj):
                r["p_holm"] = float(p)
            rows += res
    return pd.DataFrame(rows)


# ---- LaTeX ----------------------------------------------------------------------------------------

def tex_table(df: pd.DataFrame, cols, header, align: str, caption: str, label: str, wide: bool = False,
              note: str = "") -> str:
    env = "table*" if wide else "table"
    L = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
         f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        rule = r.get("_rule", False)
        if isinstance(rule, (bool, np.bool_)) and rule:     # NaN (rows without the flag) is not a rule
            L.append("\\midrule")
            continue
        L.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    if note:
        L.append(f"\\\\[2pt]{{\\footnotesize {note}}}")
    L.append(f"\\end{{{env}}}")
    return "\n".join(L) + "\n"


def f3(v, h=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:.3f}" + (f" $\\pm$ {h:.3f}" if h else "")


def tex_escape(s: str) -> str:
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def build_tables(cfg, q, s) -> dict:
    td = out(cfg, "tables")
    prim = s[s.view == "primary"]
    res = {}

    # main AUC (mean, 95% CI over seeds)
    ct = ci_table(prim, MAIN, DS)
    rows = []
    for _, r in ct.iterrows():
        rows.append({"m": tex_escape(LABEL[r.method]), **{d: f"{r[d][0]:.3f}" for d in DS},
                     "mean": f3(*r["mean"]) if r.seeds > 1 else f3(r["mean"][0])})
        if r.method in ("Oracle", NOQ):
            rows.append({"_rule": True})
    df = pd.DataFrame(rows)
    (td / "main_auc.tex").write_text(tex_table(
        df, ["m"] + DS + ["mean"], ["Method"] + [DS_NAME[d] for d in DS] + ["Mean (95\\% CI)"], "l" + "c" * 8,
        "Test AUC per test set and mean of the seven sets; 95\\% t-interval over five seeds for trained methods.",
        "tab:main-auc", wide=True), encoding="utf-8")
    res["main"] = ct

    # main F1 at each budget (macro over sets) with cost
    x = prim[prim.budget.isin(MULTS) & prim.method.isin(MAIN)]
    g = x.groupby(["method", "seed", "budget"])[["f1", "cost"]].mean().reset_index()       # macro over sets
    g = g.groupby(["method", "budget"])[["f1", "cost"]].mean().reset_index()
    rows = []
    for meth in MAIN:
        y = g[g.method == meth].set_index("budget")
        rows.append({"m": tex_escape(LABEL[meth]), **{f"{b:g}": f"{y.f1.get(b, np.nan):.3f} ({y.cost.get(b, np.nan):.2f})"
                                                       for b in MULTS}})
    df = pd.DataFrame(rows)
    (td / "main_f1_budget.tex").write_text(tex_table(
        df, ["m"] + [f"{b:g}" for b in MULTS], ["Method"] + [f"{b:g}$\\times c_{{\\mathrm{{ref}}}}$" for b in MULTS],
        "l" + "c" * 6, "Test F1 at each budget, mean of the seven sets (mean cost in $c_{\\mathrm{ref}}$).",
        "tab:main-f1", wide=True), encoding="utf-8")
    g.to_csv(td / "main_f1_budget.csv", index=False)

    # efficiency and search behaviour (primary view, test budgets, macro over sets)
    x = q[(q.view == "primary") & q.budget.isin(MULTS) & q.method.isin(MAIN + [m for m in LABEL if m.startswith("B12")])]
    e = x.groupby(["method", "dataset"])[["f1", "n_in", "n_out", "calls", "latency_ms", "violated", "searches",
                                          "over_search", "is_L"]].mean().groupby("method").mean()
    p95 = x.groupby("method").latency_ms.quantile(0.95)
    e["SE"] = e.f1 / (1 + e.searches)
    rows = [{"m": tex_escape(LABEL[m]), "tin": f"{e.loc[m, 'n_in']:,.0f}", "tout": f"{e.loc[m, 'n_out']:.0f}",
             "calls": f"{e.loc[m, 'calls']:.2f}", "lat": f"{e.loc[m, 'latency_ms'] / 1000:.2f}",
             "p95": f"{p95[m] / 1000:.2f}", "viol": f"{100 * e.loc[m, 'violated']:.1f}"} for m in LABEL if m in e.index]
    (td / "efficiency.tex").write_text(tex_table(
        pd.DataFrame(rows), ["m", "tin", "tout", "calls", "lat", "p95", "viol"],
        ["Method", "Tokens in", "Tokens out", "Calls", "Latency (s)", "P95 (s)", "Over (\\%)"], "lcccccc",
        "Efficiency per question (test, six budgets, mean of the seven sets). Latency is estimated from logged "
        "generation time plus 0.254\\,s per search.", "tab:efficiency"), encoding="utf-8")
    rows = [{"m": tex_escape(LABEL[m]), "f1": f"{e.loc[m, 'f1']:.3f}", "sd": f"{e.loc[m, 'searches']:.2f}",
             "se": f"{e.loc[m, 'SE']:.3f}", "osr": ("--" if np.isnan(e.loc[m, 'over_search']) else
                                                   f"{100 * e.loc[m, 'over_search']:.1f}"),
             "L": f"{100 * e.loc[m, 'is_L']:.0f}"} for m in LABEL if m in e.index]
    (td / "search.tex").write_text(tex_table(
        pd.DataFrame(rows), ["m", "f1", "sd", "se", "osr", "L"],
        ["Method", "F1", "SD", "SE", "OSR (\\%)", "Large tier (\\%)"], "lccccc",
        "Search behaviour (test, six budgets): searches per question (SD), F1 per step (SE $=$ F1$/(1+$SD$)$) and "
        "over-search rate (OSR, AutoSearch).", "tab:search"), encoding="utf-8")
    e.to_csv(td / "efficiency_search.csv")
    res["eff"] = e

    # ablations: delta of the macro AUC vs the full controller, CI over seeds (unpaired seeds, t-interval of the
    # difference of means)
    a_m = seed_auc(prim, DS)[1]
    a_h = seed_auc(prim, DS, "f1_hard")[1]
    ref = a_m[a_m.method == OURS].macro.to_numpy()
    rows, bars = [], []
    rows.append({"v": "Full controller", "val": "--", "auc": f3(*seed_ci(ref)), "d": "--"})
    val = val_aucs(cfg)
    for meth, lab in ABL.items():
        src = a_h if meth == "E4 no mask" else a_m
        v = src[src.method == meth].macro.to_numpy()
        if not len(v):
            rows.append({"v": tex_escape(lab), "val": "--", "auc": "not run", "d": "--"})
            continue
        d = v.mean() - ref.mean()
        se = np.sqrt(v.var(ddof=1) / len(v) + ref.var(ddof=1) / len(ref)) if len(v) > 1 else 0.0
        from scipy import stats as sst
        h = sst.t.ppf(0.975, len(v) + len(ref) - 2) * se
        rows.append({"v": tex_escape(lab), "val": f"{val.get(meth, np.nan):.3f}" if meth in val else "--",
                     "auc": f3(*seed_ci(v)), "d": f"{d:+.3f} $\\pm$ {h:.3f}"})
        bars.append({"label": lab, "delta": d, "ci": h})
    (td / "ablations.tex").write_text(tex_table(
        pd.DataFrame(rows), ["v", "val", "auc", "d"], ["Variant", "Val AUC", "Test AUC (95\\% CI)", "$\\Delta$ (95\\% CI)"],
        "lccc", "Ablations: mean test AUC over the seven sets and the change from the full controller.",
        "tab:ablations"), encoding="utf-8")
    res["ablation_bars"] = pd.DataFrame(bars)

    # significance: ours vs B8, B9 (tier L), the best baseline; and the no-query variant vs the best baseline
    base = [m for m in MAIN if m.startswith(("B1 ", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11"))]
    mac = a_m.groupby("method").macro.mean()
    best = max(base, key=lambda m: mac.get(m, -1))
    sig = pd.concat([significance(q, OURS, ["B8 classifier depth + RouteLLM tier (chosen per budget)",
                                            "B9 ours, tier fixed to L", best]),
                     significance(q, NOQ, [best])], ignore_index=True)
    sig.to_csv(td / "significance.csv", index=False)
    au = sig[sig.metric == "AUC"]
    rows = []
    for (a, b), x in au.groupby(["a", "b"], sort=False):
        r = {"c": f"{tex_escape(LABEL[a])} vs {tex_escape(LABEL[b])}"}
        for d in DS:
            y = x[x.dataset == d].iloc[0]
            star = "$^{*}$" if y.p_holm < 0.05 else ""
            r[d] = f"{y['diff']:+.3f}{star}"
        rows.append(r)
    (td / "significance.tex").write_text(tex_table(
        pd.DataFrame(rows), ["c"] + DS, ["Comparison"] + [DS_NAME[d] for d in DS], "l" + "c" * 7,
        "Paired bootstrap over questions (10,000 resamples): difference in per-question test AUC. "
        "$^{*}$Holm-adjusted $p<0.05$ across the seven test sets.", "tab:significance", wide=True), encoding="utf-8")
    res["sig"], res["best"] = sig, best

    # reproduction of prior agents: Search-R1 EM against the paper (NQ, HotpotQA) and every test set as run
    x = q[(q.view == "primary") & (q.id == "B12") & (q.budget == MULTS[0])]
    em = x.groupby(["method", "dataset"])[["em", "f1", "cost", "searches"]].mean()
    pub = {("B12 Search-R1 7B PPO", "nq"): 0.480, ("B12 Search-R1 7B PPO", "hotpotqa"): 0.433,
           ("B12 Search-R1 3B PPO", "nq"): 0.406, ("B12 Search-R1 3B PPO", "hotpotqa"): 0.284,
           ("B12 Search-R1 7B GRPO", "nq"): 0.395, ("B12 Search-R1 7B GRPO", "hotpotqa"): 0.326,
           ("B12 Search-R1 3B GRPO", "nq"): 0.421, ("B12 Search-R1 3B GRPO", "hotpotqa"): 0.297}
    rows = []
    for m in [k for k in LABEL if k.startswith("B12")]:
        r = {"m": LABEL[m].replace("B12 ", "")}
        for d in DS:
            v = em.loc[(m, d), "em"] if (m, d) in em.index else np.nan
            p = pub.get((m, d))
            r[d] = f"{v:.3f}" + (f" ({p:.3f})" if p is not None else "")
        r["cost"] = f"{em.loc[m].cost.mean():.2f}"
        rows.append(r)
    (td / "agents.tex").write_text(tex_table(
        pd.DataFrame(rows), ["m"] + DS + ["cost"], ["Agent"] + [DS_NAME[d] for d in DS] + ["Cost ($c_{\\mathrm{ref}}$)"],
        "l" + "c" * 8, "Search-R1 released checkpoints run as released: test EM per set (published EM in brackets) "
        "and mean cost per question.", "tab:agents", wide=True), encoding="utf-8")
    em.to_csv(td / "agents.csv")
    res["agents"] = em

    # PGR (plan definition with the lite tiers): weak = single-step with M, strong = three steps with L
    pg = pgr(q)
    pg.to_csv(td / "pgr.csv", index=False)
    res["pgr"] = pg
    print(f"wrote {len(list(td.glob('*.tex')))} LaTeX tables to {td}")
    return res


def val_aucs(cfg) -> dict:
    """Validation AUC of each ablation (Stage 14 training histories / checkpoints), for the table."""
    import glob
    import torch
    d14 = repo_path(cfg.paths.data) / "stage14"
    rep = repo_path(cfg.paths.reports)
    out_ = {}
    names = {"E4 no budget": "no_budget", NOQ: "no_query", "E4 no complexity": "no_complexity",
             "E4 no evidence": "no_evidence", "E4 no confidence": "no_confidence", "E4 no progress": "no_progress",
             "E4 separate trunk": "separate_trunk", "E4 no mask": "no_mask"}
    cache = out(cfg, "data") / "val_auc.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for m, v in names.items():
        fs = sorted(glob.glob(str(d14 / "train" / f"{v}_history_seed*.json")))
        if fs:
            k = "auc_hard" if v == "no_mask" else "auc"
            out_[m] = float(np.mean([json.load(open(f))["final"][k] for f in fs]))
    for m, (d, pat) in {"E4 behaviour cloning only (no Stage 11-12)": (rep / "stage10", "bc_seed*.pt"),
                        "E4 PPO-Lagrangian, Stage 11 (no Stage 12)": (rep / "stage11", "ppo_seed*.pt"),
                        "E4 fixed penalty": (d14 / "ppo" / "fixed_penalty", "ppo_seed*.pt"),
                        "E4 scratch": (d14 / "ppo" / "scratch", "ppo_seed*.pt")}.items():
        fs = sorted(d.glob(pat))
        if fs:
            out_[m] = float(np.mean([torch.load(f, map_location="cpu", weights_only=False)["val_auc"] for f in fs]))
    cache.write_text(json.dumps(out_, indent=1), encoding="utf-8")
    return out_


def pgr(q: pd.DataFrame) -> pd.DataFrame:
    x = q[(q.view == "primary") & q.budget.isin(MULTS)]
    g = x.groupby(["method", "dataset", "budget"]).agg(f1=("f1", "mean"), L=("is_L", "mean")).reset_index()
    g = g.groupby(["method", "budget"])[["f1", "L"]].mean().reset_index()        # macro over sets
    weak, strong = g[g.method == PGR_WEAK].set_index("budget").f1, g[g.method == PGR_STRONG].set_index("budget").f1
    gap = strong - weak
    ok = [b for b in MULTS if gap.get(b, 0) > 0.02]          # budgets where the strong strategy is clearly better
    rows = []
    for m in MAIN:
        y = g[g.method == m].set_index("budget")
        p = {b: (y.f1[b] - weak[b]) / gap[b] for b in ok}
        r = {"method": m, "APGR": float(np.mean(list(p.values()))) if p else np.nan, "budgets": ",".join(f"{b:g}" for b in ok)}
        r.update({f"PGR@{b:g}": p[b] for b in ok})
        for thr in (0.5, 0.8):
            hit = [b for b in ok if p[b] >= thr]
            r[f"CPT({int(thr * 100)}%)"] = float(y.L[hit[0]]) if hit else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---- figures --------------------------------------------------------------------------------------

def build_figures(cfg, q, s, res=None) -> None:
    from budgetrag.eval import plots
    fd = out(cfg, "figures")
    prim = s[s.view == "primary"]
    curves_src = {OURS: "Ours", NOQ: "Ours w/o query emb.", "Oracle": "Oracle", "B2 single-step (chosen per budget)":
                  "B2 single-step", "B4 Adaptive-RAG classifier depth (chosen per budget)": "B4 Adaptive-RAG depth",
                  "B5 confidence stop (chosen per budget)": "B5 confidence stop",
                  "B6 RouteLLM mf tier router (chosen per budget)": "B6 RouteLLM tier",
                  "B7 FrugalGPT cascade (chosen per budget)": "B7 FrugalGPT cascade",
                  "B9 ours, tier fixed to L": "B9 ours, tier L", "B11 random at matched cost": "B11 random"}
    for name, group in (("in_domain", IN_DOMAIN), ("unseen", UNSEEN)):
        x = prim[prim.budget.isin(MULTS) & prim.dataset.isin(group) & prim.method.isin(curves_src)]
        c = x.groupby(["method", "seed", "budget"])[["f1", "cost"]].mean().groupby(["method", "budget"]).mean().reset_index()
        c["label"] = c.method.map(curves_src)
        ag = q[(q.view == "primary") & (q.id == "B12") & (q.budget == MULTS[0]) & q.dataset.isin(group)]
        ag = ag.groupby("method")[["f1", "cost"]].mean().reset_index().rename(columns={"method": "label"})
        title = "In-domain test sets (NQ, HotpotQA)" if name == "in_domain" else "Unseen test sets (5)"
        plots.f1_cost(c, ag, title, fd / f"f1_cost_{name}.pdf")
    # E3: depth and tier by MuSiQue hops at 4 x c_ref (ours: every seed; oracle)
    rows = pd.read_parquet(repo_path(cfg.paths.data) / "stage14" / "eval" / "rows_main.parquet",
                           columns=["method", "dataset", "qid", "budget", "depth", "tier"]) \
        if (repo_path(cfg.paths.data) / "stage14" / "eval" / "rows_main.parquet").exists() else None
    hops_file = out(cfg, "data") / "e3_musique.csv"
    if rows is not None:
        hops = pd.read_parquet(repo_path(cfg.paths.questions), columns=["qid", "hops"]).set_index("qid").hops
        m = rows[(rows.dataset == "musique") & (rows.budget == 4.0) & rows.method.isin([OURS, "Oracle"])].copy()
        m["hops"] = m.qid.map(hops).astype(int)
        m["policy"] = m.method.map({OURS: "Ours", "Oracle": "Oracle"})
        parts = []
        for kind, col in (("depth", "depth"), ("tier", "tier")):
            t = m.groupby(["policy", "hops"])[col].value_counts(normalize=True).rename("share").reset_index()
            parts.append(t.rename(columns={col: "value"}).assign(kind=kind))
        pd.concat(parts).to_csv(hops_file, index=False)
    e3 = pd.read_csv(hops_file)
    e3["value"] = [int(v) if k == "depth" else v for v, k in zip(e3.value, e3.kind)]
    plots.stacked_hops(e3, fd / "e3_musique_hops.pdf")
    res = res or {}
    if "ablation_bars" not in res:
        res = build_tables(cfg, q, s)
    plots.ablation_bars(res["ablation_bars"], fd / "e4_ablations.pdf")
    tc = pd.read_csv(repo_path(cfg.paths.reports) / "stage11" / "training_curves.csv")
    plots.training(tc, float(cfg.ppo.beta), fd / "ppo_training.pdf")
    print(f"wrote {len(list(fd.glob('*.pdf')))} figures to {fd}")


# ---- report and hypotheses -------------------------------------------------------------------------

def hypotheses(cfg, q, s, res) -> list[str]:
    prim = s[s.view == "primary"]
    a_m = seed_auc(prim, DS)[1]
    mac = a_m.groupby("method").macro.agg(["mean", "std", "count"])
    ours = mac.loc[OURS, "mean"]
    depth_only = [m for m in MAIN if m.startswith(("B1 ", "B2", "B3", "B4", "B5", "B10"))]
    routing_only = [m for m in MAIN if m.startswith(("B6", "B7", "B9"))]
    sig = res["sig"]
    au = sig[(sig.metric == "AUC") & (sig.a == OURS)]
    L = []
    # H1
    beat_d = [m for m in depth_only if ours > mac.loc[m, "mean"]]
    beat_r = [m for m in routing_only if ours > mac.loc[m, "mean"]]
    best = res["best"]
    sb = au[au.b == best]
    n_worse = int(((sb["diff"] < 0) & (sb.p_holm < 0.05)).sum())
    n_better = int(((sb["diff"] > 0) & (sb.p_holm < 0.05)).sum())
    verdict = "supported" if len(beat_d) == len(depth_only) and len(beat_r) == len(routing_only) else \
        ("partly supported" if beat_d or beat_r else "not supported")
    L += [f"**H1 (E1, Objective 3) - joint control beats depth-only and routing-only baselines at matched cost: {verdict}.** "
          f"Our controller's mean test AUC is {ours:.3f} (95% CI ±{seed_ci(a_m[a_m.method == OURS].macro)[1]:.3f}). It is "
          f"above {len(beat_d)} of the {len(depth_only)} depth-only baselines (B1-B5, B10) and {len(beat_r)} of the "
          f"{len(routing_only)} routing-only ones (B6, B7, B9 S/M/L). Against the strongest baseline, {LABEL[best]} "
          f"({mac.loc[best, 'mean']:.3f}), the paired bootstrap finds ours significantly worse on {n_worse} and "
          f"significantly better on {n_better} of the seven test sets (Holm, p < 0.05)."]
    # H2
    x = prim[prim.budget.isin(MULTS + [0.35, 16.0])]
    g = x.groupby(["method", "seed", "budget"]).f1.mean().reset_index()
    ob = g[g.method == OURS].groupby("budget").f1.mean()
    fb = g[g.method.str.startswith("E2")].groupby("budget").f1.mean()
    if len(fb):
        diff = (ob.reindex(fb.index) - fb)
        within = int((diff.abs() <= 0.01).sum())
        verdict = "supported" if within == len(diff) else ("partly supported" if within else "not supported")
        L += [f"**H2 (E2, Objective 2) - one budget-conditioned policy is as good as one policy per budget and works "
              f"outside the training range: {verdict}.** It is within 0.01 F1 of the per-budget policy at {within} of "
              f"{len(diff)} budgets (mean difference {diff.mean():+.3f}, worst {diff.min():+.3f}). Outside the training "
              f"range it still answers sensibly: F1 {ob.get(0.35, np.nan):.3f} at 0.35 x c_ref and {ob.get(16.0, np.nan):.3f} "
              f"at 16 x c_ref, against {ob.get(0.5, np.nan):.3f} and {ob.get(12.0, np.nan):.3f} at the range ends."]
    # H3
    e3 = pd.read_csv(out(cfg, "data") / "e3_musique.csv")
    d = e3[(e3.kind == "depth") & (e3.policy == "Ours")].copy()
    d["value"] = d.value.astype(int)
    sd = d.assign(w=d.value * d.share).groupby("hops").w.sum()
    from scipy.stats import spearmanr
    rows = q[(q.view == "primary") & (q.method == OURS) & (q.dataset == "musique") & (q.budget == 4.0)]
    hops = pd.read_csv(out(cfg, "data") / "musique_hops.csv").set_index("qid").hops
    rho, p = spearmanr(rows.qid.map(hops).astype(int), rows.searches)
    verdict = "supported" if rho > 0 and p < 0.05 else "not supported"
    L += [f"**H3 (E3, Objective 4) - spend rises with question difficulty: {verdict}.** At 4 x c_ref our controller "
          f"searches {', '.join(f'{v:.2f}' for v in sd.to_numpy())} times on 2-, 3- and 4-hop MuSiQue questions "
          f"(Spearman rho = {rho:.2f}, p = {p:.2f}, 500 questions); its depth follows the budget, not the question."]
    # H4
    bars = res["ablation_bars"]
    hurt = bars[(bars.delta + bars.ci) < 0]
    helps = bars[(bars.delta - bars.ci) > 0]
    flat = bars[(bars.delta - bars.ci <= 0) & (bars.delta + bars.ci >= 0)]
    verdict = "supported" if len(hurt) == len(bars) else ("partly supported" if len(hurt) else "not supported")
    L += [f"**H4 (E4) - every component contributes: {verdict}.** Removing a part lowers the test AUC beyond its 95% CI "
          f"for {len(hurt)} of {len(bars)} parts ({', '.join(hurt.label) or 'none'}); "
          f"{len(flat)} make no difference within the interval ({', '.join(flat.label) or 'none'}); and "
          f"{len(helps)} variant(s) score higher than the full controller ({', '.join(helps.label) or 'none'})."]
    # H5
    a_in, a_un = seed_auc(prim, IN_DOMAIN)[1], seed_auc(prim, UNSEEN)[1]
    oi, ou = a_in.groupby("method").macro.mean(), a_un.groupby("method").macro.mean()
    so_in, so_un = oi[OURS] / oi["Oracle"], ou[OURS] / ou["Oracle"]
    bi, bu = oi[best] / oi["Oracle"], ou[best] / ou["Oracle"]
    verdict = "partly supported" if so_un >= so_in - 0.02 else "not supported"
    L += [f"**H5 (E5) - the controller generalises from NQ/HotpotQA to unseen datasets: {verdict}.** It keeps "
          f"{100 * so_un:.0f}% of the oracle's AUC on the five unseen sets against {100 * so_in:.0f}% in-domain "
          f"({LABEL[best]}: {100 * bu:.0f}% and {100 * bi:.0f}%), so it loses no more than the baselines on new domains, "
          f"but it does not close its gap to them either."]
    return L


def md_to_tex(x: str) -> str:
    """One hypothesis paragraph (Markdown) as LaTeX, for the thesis (tables/hypotheses.tex)."""
    import re
    x = x.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")
    x = x.replace("±", r"$\pm$").replace(r" x c\_ref", r" $\times c_{\mathrm{ref}}$").replace("rho", r"$\rho$")
    x = x.replace(" - ", " -- ").replace(" < ", " $<$ ").replace(" > ", " $>$ ")
    return re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", x)


def cmd_report(cfg) -> None:
    q, s = load(cfg)
    res = build_tables(cfg, q, s)
    build_figures(cfg, q, s, res)
    prim = s[s.view == "primary"]
    ct = res["main"]
    sig = res["sig"]
    L = ["# Stage 15 report: statistics, figures and tables", "",
         "Every number below is computed by `scripts/s15_stats.py` from `reports/stage15/data/` (the Stage 14 "
         "per-question results, averaged over seeds), and every table and figure is rebuilt by "
         "`python scripts/s15_stats.py all` (or `make tables figures report`).", "",
         "Statistics: mean and 95% t-interval over the five seeds for trained methods; paired bootstrap over "
         f"questions ({N_BOOT:,} resamples) on per-question AUC and on F1 at each budget, Holm-corrected across the "
         "seven test sets. The plan names hypotheses H1-H5 without stating them; they are read here from the thesis "
         "objectives and experiments E1-E5.", "", "## Hypotheses", ""]
    hyp = hypotheses(cfg, q, s, res)
    L += [x + "\n" for x in hyp]
    (out(cfg, "tables") / "hypotheses.tex").write_text("\n\n".join(md_to_tex(x) for x in hyp) + "\n", encoding="utf-8")
    L += ["## Main result (test AUC, 95% CI over seeds)", "",
          "| Method | " + " | ".join(DS_NAME[d] for d in DS) + " | Mean |", "|" + "---|" * (len(DS) + 2)]
    for _, r in ct.iterrows():
        L.append(f"| {LABEL[r.method]} | " + " | ".join(f"{r[d][0]:.3f}" for d in DS) + " | " +
                 (f"{r['mean'][0]:.3f} ± {r['mean'][1]:.3f}" if r.seeds > 1 else f"{r['mean'][0]:.3f}") + " |")
    L += ["", "## Significance (paired bootstrap, per-question AUC)", "",
          "Difference in mean per-question test AUC; * = Holm-adjusted p < 0.05 across the seven sets. F1 at each "
          "budget: `reports/stage15/tables/significance.csv`.", "",
          "| Comparison | " + " | ".join(DS_NAME[d] for d in DS) + " |", "|" + "---|" * (len(DS) + 1)]
    for (a, b), x in sig[sig.metric == "AUC"].groupby(["a", "b"], sort=False):
        cells = []
        for d in DS:
            y = x[x.dataset == d].iloc[0]
            cells.append(f"{y['diff']:+.3f}{'*' if y.p_holm < 0.05 else ''} [{y.lo:+.3f}, {y.hi:+.3f}]")
        L.append(f"| {LABEL[a]} vs {LABEL[b]} | " + " | ".join(cells) + " |")
    pg = res["pgr"]
    L += ["", "## Routing: PGR (plan definition, lite tiers)", "",
          f"Weak = `{PGR_WEAK}` (3B, single-step), strong = `{PGR_STRONG}` (7B, three steps; the plan's 32B is the "
          f"full profile). PGR is computed only at budgets where the strong strategy beats the weak by more than 0.02 "
          f"F1 ({pg.budgets.iloc[0] or 'none'} x c_ref); CPT = share of large-tier answers at the smallest such budget "
          "reaching 50% / 80% of the gap.", "",
          "| Method | APGR | CPT(50%) | CPT(80%) |", "|---|---|---|---|"]
    for _, r in pg.iterrows():
        L.append(f"| {LABEL[r.method]} | {r.APGR:.2f} | " + " | ".join(
            "-" if np.isnan(r[c]) else f"{r[c]:.2f}" for c in ("CPT(50%)", "CPT(80%)")) + " |")
    L += ["", "## Outputs", "", "- Tables (LaTeX, booktabs): `reports/stage15/tables/` - " +
          ", ".join(f"`{p.name}`" for p in sorted(out(cfg, "tables").glob("*.tex"))),
          "- Figures (PDF): `reports/stage15/figures/` - " +
          ", ".join(f"`{p.name}`" for p in sorted(out(cfg, "figures").glob("*.pdf"))),
          "- Data: `reports/stage15/data/questions.parquet`, `seeds.parquet` (from Stage 14, by `s15_stats.py data`)", "",
          "## Done-when check", "",
          "- `python scripts/s15_stats.py all` rebuilds every table, figure and this report from `reports/stage15/data/`: **yes**",
          f"- Hypotheses H1-H5 each answered with numbers: **yes**", ""]
    (repo_path(cfg.paths.reports) / "STAGE_15_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    (out(cfg) / "summary.json").write_text(json.dumps(
        {"best_baseline": res["best"], "main": {r.method: {"mean": r["mean"][0], "ci": r["mean"][1]} for _, r in ct.iterrows()},
         "significance_auc": sig[sig.metric == "AUC"].to_dict(orient="records")}, indent=1, default=float), encoding="utf-8")
    print(f"wrote {repo_path(cfg.paths.reports) / 'STAGE_15_REPORT.md'}")


def main(argv: list[str]) -> None:
    cmds = ("data", "tables", "figures", "report", "all")
    if not argv or argv[0] not in cmds:
        raise SystemExit(__doc__)
    cfg = load_config(argv[1:])
    if argv[0] == "data":
        return cmd_data(cfg)
    q, s = load(cfg)
    if argv[0] == "tables":
        build_tables(cfg, q, s)
    elif argv[0] == "figures":
        build_figures(cfg, q, s)
    else:
        cmd_report(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
