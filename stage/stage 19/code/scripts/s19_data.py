# ====================================================================================================
# Stage 19: Twice the training data (post-freeze)
# Source: scripts/s19_data.py (reference copy; the code that runs is the original)
# Role in this stage: 5,000 new NQ + HotpotQA training questions (train_pool2): split, root search, embeddings, complexity, then the Stage 6 rounds and cache build pointed at data/stage19/.
# ====================================================================================================

"""Stage 19 (after the earlier freezes): 5,000 more NQ + HotpotQA training questions (step 7).

    python scripts/s19_data.py prepare        # new split train_pool2, root E5 search, embeddings, complexity
    python scripts/s19_data.py round 1        # depth 0-1 jobs -> kaggle/stage6/r19c1/  (then Kaggle, as Stage 12)
    python scripts/s19_data.py round 2        # ingests round 1, searches the sub-queries, depth 2
    python scripts/s19_data.py round 3        # the same for depth 3
    python scripts/s19_data.py build          # ingests round 3, writes the train_pool2 cache + node features

New questions. Stage 1 cut each training source (NQ, HotpotQA train sets) with ONE seeded permutation
into train_pool (2,500), val (250) and live_ft (250), in that order. train_pool2 is the next 2,500 of the
same permutation for each source, so it cannot overlap any earlier split; `prepare` re-derives the
earlier slices and stops if they differ from the frozen ID lists. TriviaQA, PopQA, 2Wiki, MuSiQue and
Bamboogle stay unseen test domains.

Everything else is the Stage 6 / 8 / 12 machinery, pointed at stage-19 copies so nothing earlier changes:
questions table, Stage 2 retrieval cache and Stage 8 feature inputs are copied to data/stage19/ with the
new rows appended; the PCA and the feature scaler are the Stage 8 ones (not refitted); the complexity
classifier is the Stage 8 checkpoint, run on this workstation (its runtime scores match Kaggle's to 1e-5).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from budgetrag.config import load_config, repo_path  # noqa: E402

SPLIT = "train_pool2"
W = "data/stage19"
OVER = [f"cache.splits=[{SPLIT}]", f"cache.work={W}/work", f"cache.out={W}/cache", "cache.round_prefix=19c",
        f"paths.questions={W}/questions.parquet", f"paths.retrieval_cache={W}/retrieval_cache.parquet",
        f"features.out={W}/features", f"live.split={SPLIT}", f"live.work={W}/work", f"live.cache_out={W}/cache",
        "live.round_prefix=19c", f"live.out={W}"]


def cfg19(rest=()):
    return load_config(OVER + list(rest))


def cmd_prepare(rest) -> None:
    from transformers import AutoTokenizer
    from budgetrag.cache.build import retrieve
    from budgetrag.data import flashrag
    from budgetrag.data.splits import TRAIN_SIDE, read_ids, write_ids
    from budgetrag.features.classifier import CLASSES, ComplexityClassifier
    from budgetrag.retrieval.e5 import E5QueryEncoder

    base = load_config(list(rest))
    out = repo_path(W)
    out.mkdir(parents=True, exist_ok=True)
    raw, seed = repo_path(base.paths.raw), int(base.seeds.data)
    sizes = dict(base.splits.per_source)
    frozen = {n: set(read_ids(repo_path(base.paths.splits) / f"{n}.ids.txt")) for n in TRAIN_SIDE}
    new, by_qid = [], {}
    for ds in base.flashrag.train_sources:
        pool = flashrag.load_questions(ds, "train", raw)
        by_qid.update({q.qid: q for q in pool})
        ids = [q.qid for q in pool]
        order = np.random.default_rng(seed).permutation(len(ids))
        start = 0
        for name in TRAIN_SIDE:                       # re-derive the frozen slices: must match exactly
            part = {ids[i] for i in order[start:start + sizes[name]]}
            if not part <= frozen[name]:
                raise SystemExit(f"{ds} {name}: re-derived slice differs from the frozen ID list")
            start += sizes[name]
        new += [ids[i] for i in order[start:start + sizes["train_pool"]]]
    used = set().union(*frozen.values())
    assert not set(new) & used and len(set(new)) == len(new)
    write_ids(out / "splits" / f"{SPLIT}.ids.txt", new)

    tok = AutoTokenizer.from_pretrained(base.tokenizer)
    rows = [dict(qid=i, dataset=by_qid[i].dataset, split=SPLIT, source_split=by_qid[i].source_split,
                 question=by_qid[i].question, answers=by_qid[i].answers,
                 n_tokens=len(tok(by_qid[i].question)["input_ids"]), hops=by_qid[i].hops) for i in new]
    q0 = pd.read_parquet(repo_path(base.paths.questions))
    nq = pd.DataFrame(rows)
    nq["hops"] = nq["hops"].astype("Int64")
    pd.concat([q0, nq], ignore_index=True).to_parquet(out / "questions.parquet", index=False)
    print(f"{len(nq)} new questions: {nq.dataset.value_counts().to_dict()}")

    # root search (Stage 2's role) for the new questions
    rc = pd.read_parquet(repo_path(base.paths.retrieval_cache))
    todo = sorted(set(nq.question) - set(rc["query"]))
    hits, timing = retrieve(base, todo)
    add = pd.DataFrame({"retriever": str(base.retrieval.primary), "query": todo, "k": int(base.retrieval.topk),
                        "doc_ids": [np.array([d for d, _ in h], dtype=np.int64) for h in hits],
                        "scores": [np.array([s for _, s in h], dtype=np.float64) for h in hits]})
    pd.concat([rc, add], ignore_index=True).to_parquet(out / "retrieval_cache.parquet", index=False)
    print(f"root retrieval: {len(todo)} new queries, {timing['seconds']:.0f} s")

    # Stage 8 inputs: same PCA and scaler; embeddings and complexity for the new questions appended
    f8, f19 = repo_path(base.features.out), out / "features"
    f19.mkdir(exist_ok=True)
    for f in ("pca.npz", "scaler.json", "feature_stats.csv"):
        shutil.copyfile(f8 / f, f19 / f)
    enc = E5QueryEncoder(base.models.retriever)
    emb = enc.encode(list(nq.question))
    ntok = [len(enc.tokenizer(x, add_special_tokens=False).input_ids) for x in nq.question]
    e0 = pd.read_parquet(f8 / "question_emb.parquet")
    pd.concat([e0, pd.DataFrame({"qid": nq.qid, "n_tokens": ntok, "emb": list(emb)})],
              ignore_index=True).to_parquet(f19 / "question_emb.parquet", index=False)
    clf = ComplexityClassifier(f8 / "stage8_classifier" / "model", device="cpu", batch_size=64)
    p = clf.predict_proba(list(nq.question))
    c0 = pd.read_parquet(f8 / "complexity.parquet")
    cn = pd.DataFrame({"qid": nq.qid, "p_A": p[:, 0], "p_B": p[:, 1], "p_C": p[:, 2],
                       "pred": [CLASSES[i] for i in p.argmax(1)]})
    pd.concat([c0, cn], ignore_index=True).to_parquet(f19 / "complexity.parquet", index=False)
    print(f"complexity classes of the new questions: {cn.pred.value_counts(normalize=True).round(3).to_dict()}")


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "prepare":
        return cmd_prepare(rest)
    if cmd in ("round", "ingest"):
        import s06_cache as s6
        r = rest.pop(0)
        return s6.main([cmd, r] + OVER + rest)
    if cmd == "build":
        import s12_live
        return s12_live.cmd_build(cfg19(rest))
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
