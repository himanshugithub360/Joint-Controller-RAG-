# ====================================================================================================
# Stage 6: Building the outcome cache
# Source: tests/test_cache.py (reference copy; the code that runs is the original)
# Role in this stage: 15 nodes per question, no duplicate passages, depth-1 nodes equal the question's top-3 / top-5.
# ====================================================================================================

"""Stage 6 outcome cache: the generation store and the tree invariants (plan Stage 6, step 8)."""

from __future__ import annotations

import pandas as pd
import pytest

from budgetrag.cache import tree
from budgetrag.cache.build import GenStore, gen_key
from budgetrag.config import load_config, repo_path


def test_gen_key_depends_on_every_part():
    base = gen_key("m", "p", 32, ["\n"])
    assert base == gen_key("m", "p", 32, ["\n"])
    assert len({base, gen_key("m2", "p", 32, ["\n"]), gen_key("m", "p2", 32, ["\n"]),
                gen_key("m", "p", 48, ["\n"]), gen_key("m", "p", 32, ["</answer>"])}) == 5


def test_genstore_first_output_wins(tmp_path):
    gs = GenStore(tmp_path / "g.sqlite")
    row = lambda text: pd.DataFrame([{"key": "k1", "model": "m", "text": text, "n_in": 3, "n_out": 1,
                                       "mean_logprob": -0.5, "finish_reason": "stop", "gpu_s": 0.1}])
    assert gs.put(row("a"), "s1") == 1
    assert gs.put(row("b"), "s2") == 0
    assert gs.get(["k1"]).text.tolist() == ["a"] and gs.has(["k1", "k2"]) == {"k1"}
    assert gs.has_source("s1") and not gs.has_source("s2")
    gs.close()


CFG = load_config()
NODES = repo_path(CFG.cache.work) / "nodes.parquet"


@pytest.mark.data
@pytest.mark.skipif(not NODES.exists(), reason="run scripts/s06_cache.py round 1 first")
def test_tree_invariants():
    n = pd.read_parquet(NODES)
    assert not n.duplicated(["qid", "path"]).any()
    assert all(len(set(ids)) == len(ids) for ids in n.doc_ids)                 # no passage twice in a node
    assert all(len(s) == len(ids) for s, ids in zip(n.doc_scores, n.doc_ids))
    # depth-1 nodes are the top-3 / top-5 of the question's own retrieval
    cache = pd.read_parquet(repo_path(CFG.paths.retrieval_cache))
    top = cache[cache.retriever == CFG.retrieval.primary].set_index("query").doc_ids
    q = pd.read_parquet(repo_path(CFG.paths.questions)).set_index("qid").question
    d1 = n[n.depth == 1]
    assert all(list(ids) == list(top[q[a]][: int(p)]) for a, p, ids in zip(d1.qid, d1.path, d1.doc_ids))
    # every child extends its parent's evidence
    ev = n.set_index(["qid", "path"]).doc_ids
    deep = n[n.depth >= 2]
    assert all(list(ids[: len(ev[(a, tree.parent(p))])]) == list(ev[(a, tree.parent(p))])
               for a, p, ids in zip(deep.qid, deep.path, deep.doc_ids))
    # once all rounds ran: 15 nodes per question
    if n.depth.max() == CFG.cache.max_depth:
        assert (n.groupby("qid").size() == len(tree.paths(CFG.retrieval.K_choices, CFG.cache.max_depth))).all()
