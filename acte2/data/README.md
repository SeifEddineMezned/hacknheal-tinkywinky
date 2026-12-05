# Data
Not committed (competition data): put `train.csv`, `test.csv` here (Kaggle "HackNHeal - Acte II : la cible").
`esm2.npz` IS committed: ESM-2 embeddings of the 379 protein sequences (no labels), produced by
`src/kaggle_esm2_embeddings.py`. Without it `train.py` still runs (5-kernel model, CV 0.5245).
