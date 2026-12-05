# HackNHeal 2026 · Team TinkyWinky

This repository holds our team's code for the HackNHeal 2026 bioinformatics competition
(INSAT, Tunis, 5–6 December 2026, on Kaggle). Each act has its own folder with its code,
results and a README explaining the method.

**Team TinkyWinky:** Seif Eddine Mezned, Fares Mezned, Chiheb Bouchoucha

| Act | Task | Folder | Gene-grouped CV AUC |
|---|---|---|---|
| Acte I : la mutation | Predict whether a missense substitution is pathogenic, on unseen genes | [`acte1/`](acte1/) | 0.9786796 |
| Acte II : la cible | Predict drug-target binding strength (pKd), on unseen proteins | [`acte2/`](acte2/) | RMSE 0.4611183 |


## How we worked

- Our models are trained only on the training data each act provides. We never looked up test
  labels (forbidden by the rules); all external data we use (UniProt, AlphaFold DB, AlphaMissense,
  gnomAD) is public and label-free, and each act's README lists it.
- Each result can be reproduced from the code in the act's folder; the README gives the commands.
- Validation always mirrors the test split (for Acte I: genes never seen in training), and we did
  not tune on the public leaderboard.
- We used an AI assistant (allowed by the organisers) to help write and test the code.

## Repository layout

```
acte1/
  README.md        method, results, limits, how to reproduce
  requirements.txt
  src/             data download, features, training and prediction code
  data/            gnomAD gene constraint (competition data is not included)
  results/         cross-validation scores, feature importance, submission files
```

Competition data is not committed: it is subject to the competition rules.
