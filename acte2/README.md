# Acte II : la cible - Team TinkyWinky

Predict the binding strength (pKd) of a molecule to a protein, **on proteins never seen in training**
(303 train proteins, 76 test proteins, no overlap). Metric: RMSE (lower is better).
Reference: a constant prediction scores 2.344 on the leaderboard.

## Result (protein-grouped cross-validation, validation proteins never seen)

3 different random protein splits x 5 folds. Same rule as in Acte I: a change is kept only if it helps
consistently across the splits, never because of the public leaderboard.

| Model | CV RMSE |
|---|---|
| constant (train mean) | 0.836 |
| mean per molecule | 0.716 |
| 1 kernel: 4-mer TF-IDF similarity | 0.573 |
| 1 kernel: Smith-Waterman, full sequence | 0.530 |
| **5-kernel similarity ensemble** | **0.5245** |
| **+ ESM-2 embedding kernel (10 % weight), FINAL** | **0.5231** |

## What we noticed about the data (this drives the whole method)

* The 68 molecules are **the same in train and test**; only the proteins change. The train set is a full
  303 x 68 matrix, the test set a full 76 x 68 matrix.
* So "predict affinity of a pair" becomes **"predict the affinity profile of a new protein over 68 known molecules"**.
* 71 % of the training targets sit exactly at the detection floor (pKd 5.0 = "nothing detected"). We keep it as
  is: RMSE is minimised by the conditional mean, and the floor is a real mode of the data.
* Proteins are almost all kinases: a protein that looks like a training kinase tends to bind the same molecules
  (profile correlation rises from 0.30 for unrelated sequences to 0.83 for sequence similarity above 0.5).

## Method

1. **Protein similarity** (sequence only, no labels). Smith-Waterman local alignment (BLOSUM62), normalised by
   self-score, in four variants (full length; kinase-domain window around the HRD/DFG motifs, two
   normalisations; a lower gap penalty) plus a 4-mer TF-IDF cosine.
2. **Prediction** = similarity-weighted average of the training proteins' 68-molecule profiles, with
   weights `similarity ** alpha`. One alpha per kernel (chosen by CV). The five predictions are averaged.
3. **ESM-2** (650M) mean-pooled protein embeddings give a sixth, weaker kernel, blended at 10 %.
4. Final fit on all 303 training proteins; predictions clipped at the data floor.

It is a deliberately simple, transparent model of the interaction: a new protein inherits the behaviour of its
closest relatives. No per-pair label of the test set is ever used, nothing is looked up online.

## Honest limits

* No chemistry is used. Molecules are the same in train and test, so their identity is fully known to the model
  through the profile; it cannot generalise to new molecules (not needed here).
* ESM-2 adds only 0.0014 RMSE, within the split-to-split spread (~0.002); it is kept because it improved all
  three splits, but it is not the driver. Alignment similarity is.
* The test proteins are on average slightly closer to the training proteins than validation proteins are
  (mean best-match similarity 0.48 vs 0.42), so the test score may be a little better than CV. Unseen
  families remain hard: when no close relative exists the model falls back toward the molecule average.

## Tested and not kept

| Idea | CV RMSE | Why dropped |
|---|---|---|
| LightGBM on kNN + molecule + protein features | 0.545 | worse than the plain average (0.531) |
| LightGBM on the residual of the ensemble, blended | 0.5267 | not better than the ensemble |
| Kernel ridge regression on the alignment kernel | 0.542 | worse |
| SVD rank-20 denoising of the profile | 0.543 | removes real signal |
| Molecule-molecule ridge denoising | 0.528 | no gain |
| Per-molecule bandwidth | 0.533 | worse |
| Shrink toward molecule mean when matches are weak | 0.5246 | no gain |
| RBF kernel ridge on ESM-2 PCA | 0.589 | far weaker than alignment |
| Extra kernels (3-mer, BLOSUM45/80, gap 15) | 0.576 / 0.530 / 0.529 / 0.530 alone | ensemble of all 8: 0.5250, no gain |

### Second round (after the first model was finished)

| Idea | CV RMSE | Verdict |
|---|---|---|
| Stacking the 6 kernel predictions (non-negative least squares on leave-one-protein-out predictions) | 0.5242 | no gain: the plain average is already well calibrated |
| Affine stretch / per-molecule slope on leave-one-out predictions | 0.5238 / 0.5237 | no gain |
| Stacking gated by nearest-neighbour similarity | 0.5257 | worse |
| Several bandwidths of the same kernel averaged | 0.5238 | no gain |
| ESM-2 650M embeddings of the kinase domain only | 0.594 alone | weaker than alignment |
| ESM-2 3B embeddings (kinase domain / full length) | 0.578 / 0.582 alone, +0.0004 to +0.001 in the ensemble | inside the noise, not added |
| Pocket-region similarity: ten 20-residue blocks anchored on the conserved HRD motif, aligned separately | 0.574 alone, +0.001 in the ensemble | inside the noise, not added |

We stopped here on purpose: every remaining variant moves CV by about 0.001, smaller than the
split-to-split spread (~0.002). Picking the best of many such variants would fit the validation splits, not the
test proteins.

### Where the remaining error comes from

Out-of-fold analysis: 11 % of the pairs (strong binders, pKd above 6.5) carry 52 % of the squared error, and the
error rises when a protein has no close relative in the training set (RMSE 0.67 when the best match has
similarity below 0.15, 0.36 when it is above 0.7). Our public structural database route (KLIFS pocket annotations)
was not reachable from our environment, so pocket similarity was approximated from sequence only.

Deep drug-target models (DeepDTA/GraphDTA) were not used: the competition page itself notes they collapse on
unseen proteins, and with only 303 proteins and 68 molecules there is too little to learn an interaction
network from. A similarity model is the principled alternative here.

## Reproduce

```bash
pip install -r requirements.txt
# put train.csv and test.csv from Kaggle in data/
python src/train.py --data data --esm data/esm2.npz --out results   # ~25 s on CPU
```

`src/kaggle_esm2_embeddings.py` regenerates `data/esm2.npz` on a Kaggle GPU (a few minutes, sequences only).

## Repository

```
src/train.py                      kernels, CV, final fit, submission
src/kaggle_esm2_embeddings.py     ESM-2 embeddings (Kaggle GPU)
data/esm2.npz                     ESM-2 embeddings of the 379 sequences (no labels)
results/cv_results.csv            CV table above
results/submissions/              submission_final.csv
```
