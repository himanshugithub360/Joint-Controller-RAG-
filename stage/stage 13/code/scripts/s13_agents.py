# ====================================================================================================
# Stage 13: Baselines
# Source: scripts/s13_agents.py (reference copy; the code that runs is the original)
# Role in this stage: B12: Search-R1's released agents, one Kaggle round per turn with search on the workstation.
# ====================================================================================================

"""Stage 13, B12: Search-R1's released agents, run as released, costed with our price table.

Search-R1 interleaves generation and search: the model writes <search> q </search>, gets the top-3
E5 passages back inside <information> ... </information>, and continues, for at most max_turns
searches, then one last generation without search (search_r1/llm_agent/generation.py,
run_llm_loop). Our E5 index is searched on the workstation and the models run on Kaggle, so each
turn is one Kaggle round, like Stage 6:

    python scripts/s13_agents.py round 1      # first turn's jobs -> kaggle/stage6/r13a1/
    bash scripts/publish_jobs.sh r13a1        # job files -> branch stage6-jobs
    #   Kaggle: bash kaggle/run_stage6.sh 13a1 "00"; unzip into data/stage13/agents/r1/<zip name>/
    python scripts/s13_agents.py round 2      # ingests round 1, runs its searches, next turn's jobs
    ...                                       # rounds 3, 4, 5 (5 = the final turn, no search)
    python scripts/s13_agents.py finish       # ingests round 5, scores and costs every trajectory

Kept from Search-R1 (copied where it is not importable without verl): the prompt template
(scripts/data_process/nq_search.py, make_prefix 'base'), applied with the checkpoint's chat
template as verl's RLHFDataset does; greedy decoding; 500 new tokens per turn, cut at the first
</search> or </answer> (here vLLM stop strings: the same text under greedy decoding); the action
regex, the <information> block, the invalid-action message, top-3 passages formatted as
_passages2string; observations cut to 500 tokens and the rolling prompt to its last 4,096; EM
from its qa_em (budgetrag.eval.metrics imports it). Differences: float16 on T4s (trained in
bfloat16), and each turn's prompt is re-tokenised from text where verl concatenates token ids.

Cost: every turn is one call on a model of the same size and architecture as one of our tiers
(3B -> M, 7B -> L), priced with the primary table on its input (the whole prompt so far) and
output tokens, plus one retrieval per search.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402

# Search-R1 scripts/data_process/nq_search.py, make_prefix(template_type='base')
PREFIX = ("Answer the given question. You must conduct reasoning inside <think> and </think> first every time you "
          "get new information. After reasoning, if you find you lack some knowledge, you can call a search engine "
          "by <search> query </search> and it will return the top searched results between <information> and "
          "</information>. You can search as many times as your want. If you find no further external knowledge "
          "needed, you can directly provide the answer inside <answer> and </answer>, without detailed "
          "illustrations. For example, <answer> Beijing </answer>. Question: {question}\n")
# Search-R1 generation.py, execute_predictions
INVALID = ("\nMy previous action is invalid. If I want to search, I should put the query between <search> and "
           "</search>. If I want to give the final answer, I should put the answer between <answer> and </answer>. "
           "Let me try again.\n")
ACTION = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
STOP = ["</search>", "</answer>"]


def A(cfg):
    return cfg.agents.searchr1


def work(cfg) -> Path:
    p = repo_path(A(cfg).work)
    p.mkdir(parents=True, exist_ok=True)
    return p


def jobs_dir(cfg, r: int) -> Path:
    return repo_path(cfg.cache.jobs_dir) / f"r{A(cfg).round_prefix}{r}"


_TOK = {}


def tokenizer(model: str):
    if model not in _TOK:
        from transformers import AutoTokenizer
        _TOK[model] = AutoTokenizer.from_pretrained(model)
    return _TOK[model]


def question_text(q: str) -> str:
    q = q.strip()
    return q if q.endswith("?") else q + "?"        # as Search-R1's infer.py


def start_prompt(model: str, question: str) -> str:
    tok = tokenizer(model)
    chat = [{"role": "user", "content": PREFIX.replace("{question}", question_text(question))}]
    if tok.chat_template:
        return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    return chat[0]["content"]


def cut_left(model: str, text: str, n: int) -> str:
    tok = tokenizer(model)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return text if len(ids) <= n else tok.decode(ids[-n:])


def cut_right(model: str, text: str, n: int) -> str:
    tok = tokenizer(model)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return text if len(ids) <= n else tok.decode(ids[:n])


def state_path(cfg) -> Path:
    return work(cfg) / "state.parquet"


def load_state(cfg) -> pd.DataFrame:
    s = pd.read_parquet(state_path(cfg))
    for c in ("calls", "queries"):
        s[c] = s[c].map(json.loads)
    return s


def save_state(cfg, s: pd.DataFrame) -> None:
    out = s.copy()
    for c in ("calls", "queries"):
        out[c] = out[c].map(json.dumps)
    tmp = state_path(cfg).with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(state_path(cfg))


def init_state(cfg) -> pd.DataFrame:
    q = pd.read_parquet(repo_path(cfg.paths.questions))
    q = q[q.split.isin(list(A(cfg).splits))]
    rows = []
    for agent, model in A(cfg).models.items():
        for r in q.itertuples():
            rows.append({"tid": f"{agent}|{r.qid}", "agent": agent, "model": model, "qid": r.qid, "split": r.split,
                         "dataset": r.dataset, "prompt0": start_prompt(model, r.question), "text": "", "turns": 0,
                         "searches": 0, "invalid": 0, "done": False, "answer": None, "calls": [], "queries": []})
    return pd.DataFrame(rows)


def outputs(cfg, r: int) -> dict[str, dict]:
    files = sorted((work(cfg) / f"r{r}").rglob("*.jsonl"))
    if not files:
        raise SystemExit(f"no Kaggle outputs under {work(cfg) / f'r{r}'}: unzip round {r}'s zip there")
    out = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                x = json.loads(line)
                out[x["job_id"]] = x
    return out


def search(cfg, queries: list[str]) -> list[str]:
    """Search-R1's observation for each query: top-k E5 passages, _passages2string, <information> block."""
    from budgetrag.cache.build import Store, retrieve
    from budgetrag.llm.prompts import format_passages
    k = int(A(cfg).topk)
    hits, _ = retrieve(cfg, queries)
    store = Store(cfg)
    store.ensure({d for h in hits for d, _ in h[:k]})
    return [f"\n\n<information>{format_passages(store.docs([d for d, _ in h[:k]])).strip()}</information>\n\n"
            for h in hits]


def ingest(cfg, s: pd.DataFrame, r: int) -> pd.DataFrame:
    a = A(cfg)
    got = outputs(cfg, r)
    final = r > int(a.max_turns)
    pend = []                                         # (row index, response, query) awaiting a search
    n_new = 0
    for i in np.flatnonzero(~s.done.to_numpy()):
        row = s.iloc[i]
        jid = f"{row.tid}|r{r}"
        if jid not in got:
            raise SystemExit(f"round {r}: no output for {jid}")
        g = got[jid]
        n_new += 1
        resp = g["text"]
        if "</search>" in resp:
            resp = resp.split("</search>")[0] + "</search>"
        elif "</answer>" in resp:
            resp = resp.split("</answer>")[0] + "</answer>"
        s.at[s.index[i], "calls"] = row.calls + [{"round": r, "n_in": g["n_in"], "n_out": g["n_out"], "gpu_s": g["gpu_s"],
                                                  "finish": g["finish_reason"]}]
        s.at[s.index[i], "turns"] = row.turns + 1
        m = ACTION.search(resp)
        act, content = (m.group(1), m.group(2).strip()) if m else (None, "")
        if act == "answer":
            s.at[s.index[i], "text"] = row.text + resp
            s.at[s.index[i], "answer"] = content
            s.at[s.index[i], "done"] = True
        elif final:                                   # last turn: no search, no answer -> no answer
            s.at[s.index[i], "text"] = row.text + resp
            s.at[s.index[i], "done"] = True
        elif act == "search":
            pend.append((i, resp, content))
        else:
            s.at[s.index[i], "text"] = row.text + resp + cut_right(row.model, INVALID, int(a.max_obs_length))
            s.at[s.index[i], "invalid"] = row.invalid + 1
    if pend:
        t0 = time.time()
        obs = search(cfg, [q for _, _, q in pend])
        for (i, resp, q), o in zip(pend, obs):
            row = s.iloc[i]
            s.at[s.index[i], "text"] = row.text + resp + cut_right(row.model, o, int(a.max_obs_length))
            s.at[s.index[i], "searches"] = row.searches + 1
            s.at[s.index[i], "queries"] = row.queries + [q]
        print(f"  {len(pend)} searches in {time.time() - t0:.0f} s")
    done = s.done.sum()
    print(f"round {r}: {n_new} outputs ingested; {done} of {len(s)} trajectories done "
          f"({int(s.answer.notna().sum())} with an answer)")
    return s


def write_jobs(cfg, s: pd.DataFrame, r: int) -> None:
    a = A(cfg)
    live = s[~s.done]
    jobs = []
    for row in live.itertuples():
        prompt = cut_left(row.model, row.prompt0 + row.text, int(a.max_prompt_length))
        jobs.append({"job_id": f"{row.tid}|r{r}", "qid": row.qid, "tier": row.agent, "kind": "searchr1", "shard": 0,
                     "max_tokens": int(a.max_response_length), "stop": STOP, "include_stop": True, "prompt": prompt})
    d = jobs_dir(cfg, r)
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*"):
        f.unlink()
    order = list(a.models)
    jobs.sort(key=lambda j: (order.index(j["tier"]), j["qid"]))
    with gzip.open(d / "shard_00.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    counts = pd.Series([j["tier"] for j in jobs]).value_counts().to_dict()
    from budgetrag.config import git_hash
    meta = {"stage": 13, "round": r, "agent": "Search-R1", "git_hash": git_hash(), "n_jobs": len(jobs),
            "jobs_per_tier": counts, "run_tiers": [t for t in order if t in counts], "models": dict(a.models),
            "tensor_parallel": dict(a.tensor_parallel), "dtype": str(cfg.models.dtype),
            "max_model_len": int(a.max_model_len), "seed": int(cfg.llm.seed),
            "gpu_memory_utilization": float(cfg.llm.gpu_memory_utilization), "batch_size": int(cfg.llm.batch_size),
            "clean_hf_cache": True, "shards": [0]}
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size = (d / "shard_00.jsonl.gz").stat().st_size / 1e6
    print(f"round {r}: {len(jobs)} jobs {counts} -> {d} ({size:.1f} MB)")


def cmd_round(cfg, r: int) -> None:
    if r == 1:
        if state_path(cfg).exists():
            raise SystemExit(f"{state_path(cfg)} exists: round 1 was already written")
        save_run_config(cfg, work(cfg))
        s = init_state(cfg)
    else:
        s = load_state(cfg)
        live = s[~s.done]
        if (live.turns == r - 2).all():           # round r - 1's outputs not ingested yet
            s = ingest(cfg, s, r - 1)
        elif not (live.turns == r - 1).all():
            raise SystemExit(f"state does not follow round {r - 1}: turns {sorted(live.turns.unique())}")
    save_state(cfg, s)
    if r > int(A(cfg).max_turns) + 1:
        raise SystemExit(f"no round {r}: at most max_turns + 1 = {int(A(cfg).max_turns) + 1}")
    if (~s.done).any():
        write_jobs(cfg, s, r)
    else:
        print("every trajectory is done: run `finish`")


# ---- scoring ------------------------------------------------------------------------------------

def score(cfg) -> pd.DataFrame:
    from budgetrag.cost.model import call_cost
    from budgetrag.cost.prices import load_prices
    from budgetrag.eval.metrics import exact_match, f1
    from s10_bc import c_ref
    s = load_state(cfg)
    if not s.done.all():
        last = int(s.turns.max())
        s = ingest(cfg, s, last + 1)
        save_state(cfg, s)
    if not s.done.all():
        raise SystemExit("some trajectories are not done: run the remaining rounds")
    q = pd.read_parquet(repo_path(cfg.paths.questions)).set_index("qid")
    prim = load_prices(repo_path(cfg.cost.primary))
    tiers = dict(cfg.models.tiers)
    a = A(cfg)
    rows = []
    for r in s.itertuples():
        golds = list(q.at[r.qid, "answers"])
        model = tiers[a.price_as[r.agent]]
        llm = sum(float(call_cost(prim, model, c["n_in"], c["n_out"])) for c in r.calls)
        ret = r.searches * float(prim.retrieval_usd)
        ans = r.answer or ""
        rows.append({"agent": r.agent, "model": r.model, "qid": r.qid, "split": r.split, "dataset": r.dataset,
                     "answer": r.answer, "em": float(exact_match(ans, golds)) if r.answer is not None else 0.0,
                     "f1": float(f1(ans, golds)) if r.answer is not None else 0.0, "turns": r.turns,
                     "searches": r.searches, "invalid": r.invalid, "n_in": sum(c["n_in"] for c in r.calls),
                     "n_out": sum(c["n_out"] for c in r.calls), "gpu_s": sum(c["gpu_s"] for c in r.calls),
                     "cost_llm": llm, "cost_retrieval": ret, "cost": llm + ret, "cost_cref": (llm + ret) / c_ref(cfg)})
    df = pd.DataFrame(rows)
    df.to_parquet(work(cfg) / "trajectories.parquet", index=False)
    return df


def cmd_finish(cfg) -> None:
    df = score(cfg)
    g = df.groupby(["agent", "split"]).agg(em=("em", "mean"), f1=("f1", "mean"), cost=("cost_cref", "mean"),
                                           searches=("searches", "mean"), answered=("answer", lambda x: x.notna().mean()))
    print(g.round(3).to_string())


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("round", "finish"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "round":
        r = int(rest.pop(0))
        return cmd_round(load_config(rest), r)
    return cmd_finish(load_config(rest))


if __name__ == "__main__":
    main(sys.argv[1:])
