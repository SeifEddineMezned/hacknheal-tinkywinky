# Acte I : la mutation — Team TinkyWinky

Predicting whether a missense substitution is pathogenic, on genes the model has never seen.

Kaggle competition: `hack-n-heal-p1` (ClinVar, GRCh38, COSMIC Cancer Gene Census genes; 18,962 training
variants, 5,239 test variants, no gene shared between train and test). Metric: ROC AUC.

## Results (5-fold cross-validation grouped by gene, repeated over 3 different gene splits)

Validation genes are never seen in training, exactly like the test set. Every number is the mean over
3 different gene splits (spread between splits about 0.001-0.002). Feature groups were kept when
they raised the mean by more than that spread (the neighbour-context group is neutral and kept). Nothing was tuned on the public leaderboard. Reproduced by `src/train.py`
(`results/cv_results.csv`).

| Model | CV AUC |
|---|---|
| Host reference: gene name only | 0.627 (given by host) |
| Host reference: substitution + position | 0.710 (given by host) |
| Our substitution + position model | 0.811 |
| AlphaMissense score alone, no training | 0.958 |
| Our model **without** AlphaMissense | 0.929 |
| Base: AlphaMissense + pLDDT + physico-chemistry | 0.968 |
| + hotspot / cluster features | 0.972 |
| + gene-level AlphaMissense summary | 0.974 |
| + gnomAD gene constraint, LightGBM | 0.976 |
| **FINAL: LightGBM + XGBoost rank average** | **0.976** |

## Method

1. **Representation, not architecture.** Test genes are unseen, so the gene symbol is useless.
   Everything the model sees describes the *substitution* and the *residue*, never the gene's name.
2. **External, label-free data** (`src/fetch_external.py`):
   UniProt canonical sequences, AlphaMissense substitution scores (Cheng et al., *Science* 2023),
   AlphaFold per-residue confidence (pLDDT). No ClinVar or other variant labels are ever downloaded.
   AlphaFold DB has no per-protein AlphaMissense file for 28 long proteins (NF1, APC, BRCA2, ATM, ...);
   `src/kaggle_alphamissense_long_proteins.py` extracts them from the full AlphaMissense release.
   gnomAD v4 gene constraint adds how strongly each gene is under selection in humans.
3. **Position realignment.** ClinVar positions follow RefSeq/MANE transcripts; about 5% of variants did
   not match the UniProt residue. We find per-gene integer offsets that realign the given reference
   amino acids (966 train and 103 test variants realigned), which raised CV AUC from 0.961 to 0.967.
4. **Features** (`src/features.py`), 41 in total:
   - physico-chemistry of the change: BLOSUM62, Grantham, change in hydrophobicity, volume and charge,
     reference and alternate amino acid;
   - AlphaMissense: this substitution's score; mean, min and max of the 19 possible substitutions at
     the residue (how intolerant the residue is, a conservation proxy); window averages; the protein's
     overall intolerance;
   - structure: pLDDT at the residue and around it (low pLDDT ~ disordered, tolerant regions);
   - hotspots (ACMG PM1/PM5 analogues): number of variants listed at the same residue and within
     ±10 residues. Computed from positions only, never from labels;
   - gene-level summary: mean AlphaMissense score of the variants listed for the gene and this
     variant's rank among them (no labels);
   - gnomAD v4 gene constraint: missense Z, observed/expected missense and LoF ratios, pLI
     (`src/fetch_gnomad_constraint.py`, copy in `data/gnomad_constraint.csv`, CC0).
5. **Model**: LightGBM (600 trees, learning rate 0.03, 31 leaves) and XGBoost (800 trees, depth 5),
   each averaged over 5 seeds, then rank-averaged.
6. **Validation**: `GroupKFold` by gene, mirroring the unseen-gene test split. We tune on CV only, not
   on the public leaderboard (40% of the test set).

## Honest limits

- AlphaMissense carries most of the signal (it is a deep model derived from AlphaFold). Our model adds
  +0.018 AUC over it, and without it still reaches 0.929.
- AlphaMissense was calibrated with ClinVar, so part of its accuracy on ClinVar may be flattering
  (the circularity the host warns about). It was not trained on ClinVar labels.
- The hotspot features partly reflect how ClinVar collects variants (suspected hotspots are sequenced
  more). `submission_no_hotspot.csv` avoids them.
- AlphaMissense data are licensed CC BY-NC-SA 4.0 (non-commercial).

## Reproduce

```bash
cd acte1
pip install -r requirements.txt
# put train.csv, test.csv in data/
python src/fetch_external.py --data data --cache cache
python src/fetch_gnomad_constraint.py --data data --cache cache   # optional: a copy is in data/
# run src/kaggle_alphamissense_long_proteins.py in a Kaggle notebook (Internet on),
# download am_missing.csv.gz and put it in cache/
python src/train.py --data data --cache cache --out results
```

## Repository

```
src/fetch_external.py                     UniProt, AlphaMissense, pLDDT downloads
src/kaggle_alphamissense_long_proteins.py AlphaMissense for long proteins (run on Kaggle)
src/fetch_gnomad_constraint.py            gnomAD gene constraint (copy in data/)
src/features.py                           realignment + 41 features
src/train.py                              gene-grouped CV, ablations, final predictions
results/cv_results.csv                    CV AUC of every feature set
results/feature_importance.csv            LightGBM gain share
results/submissions/                      submission files
```
