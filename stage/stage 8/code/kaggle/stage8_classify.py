# ====================================================================================================
# Stage 8: Features and the complexity classifier
# Source: kaggle/stage8_classify.py (reference copy; the code that runs is the original)
# Role in this stage: Kaggle side: class probabilities for every question from the trained classifier.
# ====================================================================================================

"""Stage 8 on Kaggle: complexity-class probabilities from a trained Adaptive-RAG classifier.

Runs in the classifier's own pinned environment (envs/adaptive-rag-classifier.txt), standalone.
Scoring is the one in Adaptive-RAG classifier/run_classifier.py (do_eval branch): the input is
question.strip() truncated to 384 tokens, generate() returns the first-step scores, and the
probabilities are a softmax over the scores of the tokens 'A', 'B', 'C' (no retrieval,
single-step, multi-step). Writes one CSV row per question: qid, p_A, p_B, p_C, pred.

  python stage8_classify.py --model DIR --questions Q.jsonl.gz --out probs.csv
  python stage8_classify.py --model DIR --valid valid.json --out valid_probs.csv   (also prints accuracy)
"""

import argparse
import gzip
import json

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load(args):
    if args.questions:
        with gzip.open(args.questions, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        return [r["qid"] for r in rows], [r["question"] for r in rows], None
    rows = json.load(open(args.valid, encoding="utf-8"))
    return [r["id"] for r in rows], [r["question"] for r in rows], [r["answer"] for r in rows]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--questions")
    ap.add_argument("--valid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=100)      # run_classifier's eval batch size
    ap.add_argument("--max_seq_length", type=int, default=384)
    ap.add_argument("--max_answer_length", type=int, default=30)  # run_classifier's default
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(dev).eval()
    ids = [tok("A").input_ids[0], tok("B").input_ids[0], tok("C").input_ids[0]]
    qids, qs, gold = load(args)
    probs = []
    for i in range(0, len(qs), args.batch_size):
        batch = tok([q.strip() for q in qs[i:i + args.batch_size]], truncation=True,
                    max_length=min(args.max_seq_length, tok.model_max_length), padding=True, return_tensors="pt").to(dev)
        scores = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                return_dict_in_generate=True, output_scores=True,
                                max_length=args.max_answer_length).scores[0]
        p = torch.nn.functional.softmax(torch.stack([scores[:, j] for j in ids]), dim=0).T
        probs.append(p.float().cpu().numpy())
    probs = np.concatenate(probs)
    pred = ["ABC"[j] for j in probs.argmax(1)]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("qid,p_A,p_B,p_C,pred\n")
        for q, p, c in zip(qids, probs, pred):
            f.write(f"{q},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g},{c}\n")
    print(f"{len(qids)} questions -> {args.out}; classes {dict(zip(*np.unique(pred, return_counts=True)))}")
    if gold is not None:
        acc = 100.0 * float(np.mean([a == b for a, b in zip(pred, gold)]))   # percent, as run_classifier
        print(json.dumps({"final_acc_score": acc, "n": len(gold)}))


if __name__ == "__main__":
    main()
