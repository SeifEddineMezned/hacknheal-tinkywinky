"""Run inside a Kaggle notebook (Internet on).

AlphaFold DB has no per-protein AlphaMissense file for some long proteins
(NF1, APC, BRCA2, ATM, KMT2D, ...). The full AlphaMissense release does cover them.
This script downloads the release (~1.2 GB), keeps only the needed proteins and
writes cache/am_missing.csv.gz (~7 MB) to download and place in the repo's cache/ folder.

AlphaMissense: Cheng et al., Science 2023. Data licence: CC BY-NC-SA 4.0.
"""
import os
import subprocess

import pandas as pd

# printed by src/fetch_external.py
ACCESSIONS = {
    "P25054", "Q8NFD5", "Q13315", "P46100", "Q9Y2T1", "Q5H9F3", "P51587", "Q96RK0", "P33076",
    "P02452", "Q14517", "Q6V0I7", "P84996", "P20823", "Q03164", "Q8NEZ4", "O14686", "Q9NZR2",
    "O00255", "P21359", "Q15154", "P23467", "P49792", "Q63HN8", "P27635", "Q96T58", "Q9Y4A5",
    "Q15911",
}
URL = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz"

subprocess.run(f"wget -q {URL} -O /tmp/am.tsv.gz", shell=True, check=True)
chunks = pd.read_csv("/tmp/am.tsv.gz", sep="\t", skiprows=3, chunksize=5_000_000)
df = pd.concat([c[c.uniprot_id.isin(ACCESSIONS)] for c in chunks])
os.makedirs("/kaggle/working", exist_ok=True)
df[["uniprot_id", "protein_variant", "am_pathogenicity"]].to_csv(
    "/kaggle/working/am_missing.csv.gz", index=False, compression="gzip")
print(df.shape, df.uniprot_id.nunique(), "proteins")
