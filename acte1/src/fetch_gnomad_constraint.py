"""Gene-level mutational constraint from gnomAD v4 (missense Z, observed/expected ratios, pLI).

Genes under strong purifying selection in the human population tolerate fewer missense
changes, so a variant in such a gene is more likely to be pathogenic. These are gene-level
population statistics (CC0), not variant labels.

Writes cache/gnomad_constraint.csv. A copy made on 5 Dec 2026 is in data/gnomad_constraint.csv.
gnomAD allows ~10 queries per minute, so 307 genes take about 30 minutes.

Usage:  python src/fetch_gnomad_constraint.py --data data --cache cache
"""
import argparse
import os
import time

import pandas as pd
import requests

QUERY = """query($g: String!) { gene(gene_symbol: $g, reference_genome: GRCh38) {
  gnomad_constraint { mis_z oe_mis oe_mis_upper lof_z oe_lof_upper pli } } }"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    genes = sorted(set(pd.read_csv(f"{a.data}/train.csv").gene) | set(pd.read_csv(f"{a.data}/test.csv").gene))
    rows = []
    for g in genes:
        r = requests.post("https://gnomad.broadinstitute.org/api", json={"query": QUERY, "variables": {"g": g}}, timeout=60)
        c = ((r.json().get("data") or {}).get("gene") or {}).get("gnomad_constraint") or {}
        rows.append({"gene": g, **c})
        time.sleep(6)
    os.makedirs(a.cache, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{a.cache}/gnomad_constraint.csv", index=False)


if __name__ == "__main__":
    main()
