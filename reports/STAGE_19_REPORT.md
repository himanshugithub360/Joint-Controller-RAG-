# Stage 19 report: twice the training data (post-freeze, step 7)

**Runs after the Stage 14, 17 and 18 freezes; reported next to them.** Scripts `scripts/s19_data.py`
(new questions and their outcome cache), `scripts/s19_train.py` (labels, training, decision, test) and
`kaggle/stage19/` (Kaggle driver); artefacts in `reports/stage19/`.

## Question

Every controller so far learned from the same 5,000 training questions (2,500 NQ + 2,500 HotpotQA).
Stage 18 found that answer correctness is hard to predict from transferable features, so more examples of
the same kind are the most direct thing to try: does doubling the training questions move the Stage 17
controller?

## New data

- **Questions.** train_pool2: the next 2,500 NQ and 2,500 HotpotQA training questions of the Stage 1
  seeded permutation, so they cannot overlap any earlier split (`prepare` re-derives the frozen slices and
  stops if they differ). The five other datasets stay unseen test domains.
- **Outcome cache.** Built exactly as before (Stage 2 root search, Stage 6 three-round tree on Kaggle T4s,
  sub-query searches on the workstation, Stage 8 features with the unchanged PCA and scaler): 5,000
  questions x 15 nodes x 3 tiers = 225,000 rows, 75,000 nodes x 82 features, 30.8 Kaggle GPU-hours.
  Its outcome profile matches the validation split's (best-anything F1 0.754 vs 0.748; L tier at depth 0
  to 3: 0.29 / 0.52 / 0.55 / 0.56 vs 0.29 / 0.51 / 0.53 / 0.56).
- **Labels.** 20 budgets per question, B_0 ~ U[0.5, 12] x c_ref (new seed 19), set-valued oracle labels
  as Stage 10: 755,638 labelled states, appended to Stage 10's 744,862 (1,500,500 in all).

## Controller and rule

Stage 17's primary method unchanged except for the data: behaviour cloning without the question
embedding, single networks, same hyperparameters and early stopping, fresh seeds 10-14. Rule written into
the code before the test run: Stage 19 replaces Stage 17 as the primary method only if its mean validation
AUC is above Stage 17's (0.4489).

## Validation (decides)

| Seeds | 10 | 11 | 12 | 13 | 14 | Mean |
|---|---|---|---|---|---|---|
| Validation AUC | 0.4515 | 0.4518 | 0.4516 | 0.4511 | 0.4506 | **0.4513** |

All five seeds are above Stage 17's mean (0.4489; its seeds 0.447-0.450). **Adopted: Stage 19 is the
primary method from here on.** Training took 3-4 min per seed on the workstation CPU.

## Test (one run)

| Method | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle | Mean |
|---|---|---|---|---|---|---|---|---|
| **Stage 19 (10k questions)** | 0.439 | 0.352 | 0.630 | 0.403 | 0.345 | 0.137 | 0.254 | **0.366 ± 0.0003** |
| Stage 17 (5k questions) | 0.436 | 0.351 | 0.628 | 0.404 | 0.346 | 0.137 | 0.248 | 0.364 |
| B5 confidence stop | 0.438 | 0.353 | 0.616 | 0.399 | 0.347 | 0.122 | 0.237 | 0.359 |

(± is the 95% t-interval over the five seeds; seeds 0.3655-0.3662.)

Paired bootstrap (10,000 resamples), Holm across the seven sets:

- **vs Stage 17:** higher on four sets, level on MuSiQue, lower on two (2Wiki -0.001, PopQA -0.0003); nothing significant
  after Holm. NQ (+0.003, 95% CI +0.0005 to +0.0055) and Bamboogle (+0.005, +0.0008 to +0.011) are
  positive before correction (Holm p 0.12 and 0.13).
- **vs B5:** significantly better on TriviaQA (+0.015, p 0.004) and MuSiQue (+0.015, p 0.001), not
  significantly worse on any set; the same two sets as Stage 17.

Where the gain comes from (mean F1 over all test questions):

| Budget (x c_ref) | 0.5 | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|---|
| Stage 19 | 0.262 | 0.281 | 0.397 | 0.438 | 0.453 | 0.454 |
| Stage 17 | 0.262 | 0.281 | 0.398 | 0.437 | 0.449 | 0.451 |

Mean cost 2.52 c_ref, 0.31% of answers over budget. B9 (our controller with the tier fixed to L) is
still 0.0004 higher (0.3662) but overspends on 2.0% of answers, six times as often.

## Findings

- Doubling the training questions helps consistently but slightly: validation +0.0024 (every seed above
  every Stage 17 seed), test +0.0014 AUC. The gain is in the large budgets (8-12 x c_ref, +0.003-0.004
  F1), where the controller decides whether a third search is worth it. Tight budgets do not change,
  because there the mask leaves few choices.
- The in-domain sets (NQ, HotpotQA) and Bamboogle gain most; the other out-of-domain sets are level, so
  more of the same two datasets does not by itself buy transfer.
- At about 31 GPU-hours for +0.0014 AUC, more data of this kind has a low return. With Stage 18's
  finding, this points to the observation (what the controller can know before answering), not the
  amount of data or the learning method, as the limit: the oracle on the same cache reaches 0.556.

## Reproduce

    python scripts/s19_data.py prepare                     # new split, root search, embeddings, complexity
    python scripts/s19_data.py round 1                     # then Kaggle; rounds 2 and 3 likewise:
    bash kaggle/stage19/drive.sh 1 > data/stage19/kaggle/drive.log 2>&1   # all rounds + build (~31 GPU-h)
    python scripts/s19_train.py data                       # labels, ~20 s
    python scripts/s19_train.py train --seed=10            # ... --seed=14, 3-4 min each (CPU)
    python scripts/s19_train.py tune
    python scripts/s19_train.py freeze
    python scripts/s19_train.py test                       # refuses to run twice or after any change
