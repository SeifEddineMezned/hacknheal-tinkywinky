"""Download the external, public, label-free data used as features.

For every gene in train.csv / test.csv:
  * UniProt (reviewed, human) canonical sequence and accession
  * AlphaMissense per-protein substitution scores (AlphaFold DB)
  * AlphaFold per-residue confidence (pLDDT)

No variant labels are downloaded: ClinVar / UniProt "natural variant" annotations are
never queried (looking up test labels is forbidden by the competition rules).

Usage:  python src/fetch_external.py --data data --cache cache
"""
import argparse, io, json, os, time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

S = requests.Session()


def _get(url, timeout=90):
    for i in range(4):
        try:
            r = S.get(url, timeout=timeout)
            if r.status_code in (200, 404):
                return r
        except Exception:
            pass
        time.sleep(1 + i)
    return None


def uniprot_for_gene(gene, cache):
    p = f"{cache}/up_{gene}.json"
    if os.path.exists(p):
        return json.load(open(p))
    q = ("https://rest.uniprot.org/uniprotkb/search?query=(gene_exact:%s)+AND+organism_id:9606"
         "+AND+reviewed:true&fields=accession,sequence,gene_primary&format=tsv" % gene)
    r = _get(q)
    rec = {}
    if r is not None and r.status_code == 200 and r.text.count("\n") > 1:
        df = pd.read_csv(io.StringIO(r.text), sep="\t")
        d = df[df["Gene Names (primary)"] == gene]
        if len(d) == 0:
            d = df
        rec = {"acc": d.iloc[0]["Entry"], "seq": d.iloc[0]["Sequence"]}
    json.dump(rec, open(p, "w"))
    return rec


def alphamissense_for_acc(acc, cache):
    p = f"{cache}/am_{acc}.csv"
    if os.path.exists(p) and os.path.getsize(p) > 100:
        return
    r = _get(f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-aa-substitutions.csv", 120)
    txt = r.text if (r is not None and r.status_code == 200) else "protein_variant,am_pathogenicity,am_class\n"
    open(p, "w").write(txt)


def plddt_for_acc(acc, cache):
    p = f"{cache}/pl_{acc}.json"
    if os.path.exists(p) and os.path.getsize(p) > 5:
        return
    out = []
    r = _get(f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-confidence_v6.json")
    if r is not None and r.status_code == 200:
        out = r.json().get("confidenceScore", [])
    json.dump(out, open(p, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    genes = sorted(set(pd.read_csv(f"{a.data}/train.csv").gene) | set(pd.read_csv(f"{a.data}/test.csv").gene))
    with ThreadPoolExecutor(8) as ex:
        ups = dict(zip(genes, ex.map(lambda g: uniprot_for_gene(g, a.cache), genes)))
    accs = sorted({v["acc"] for v in ups.values() if v})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda x: alphamissense_for_acc(x, a.cache), accs))
        list(ex.map(lambda x: plddt_for_acc(x, a.cache), accs))
    empty = [acc for acc in accs if os.path.getsize(f"{a.cache}/am_{acc}.csv") < 100]
    print(f"{len(genes)} genes, {len(accs)} proteins; {len(empty)} without a per-protein AlphaMissense file.")
    print("Run src/kaggle_alphamissense_long_proteins.py in a Kaggle notebook for these accessions:")
    print(",".join(empty))


if __name__ == "__main__":
    main()
