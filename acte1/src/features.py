"""Feature engineering for missense pathogenicity (gene-agnostic: test genes are unseen).

Feature groups
  1. Substitution physico-chemistry: BLOSUM62, Grantham distance, change in
     hydrophobicity / volume / charge, reference and alternate amino acid.
  2. Protein context: protein length, relative position, sequence check.
  3. AlphaMissense (Cheng et al. 2023): score of this substitution, mean / min / max over
     the 19 substitutions at the residue (position sensitivity, a conservation proxy),
     windowed means (+-1, +-2, 5, 11, 21 residues), gene-level mean and spread.
  4. AlphaFold structure confidence (pLDDT) at the residue, in an 11-residue window,
     and over the protein (low pLDDT ~ disordered region, tolerant to mutation).
  5. Mutation hotspot / cluster features (ACMG PM1 / PM5 analogues): number of variants
     listed at the same residue and within +-10 residues in the same file.
     Computed from variant positions only, never from labels.

Position realignment: ClinVar positions follow RefSeq/MANE transcripts, which sometimes
differ from the UniProt canonical isoform. For each gene we find integer offsets that
align the given reference amino acids to the UniProt sequence and move each variant to
the first offset (0 first) where its reference residue matches.
"""
import json
import os

import numpy as np
import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"
_BL_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BL_ROWS = """A 4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
R -1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
N -2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
D -2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
C 0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
E -1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
G 0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
H -2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
L -1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
K -1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
M -1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
F -2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
S 1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
T 0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
V 0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
BLOSUM = {}
for _line in _BL_ROWS.split("\n"):
    _p = _line.split()
    for _j, _v in enumerate(_p[1:]):
        BLOSUM[(_p[0], _BL_ORDER[_j])] = int(_v)

HYD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
           L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)  # Kyte-Doolittle
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7,
           L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHG = dict(D=-1, E=-1, K=1, R=1, H=0.1)
# Grantham (1974) composition / polarity / volume
_GC = dict(S=1.42, R=0.65, L=0, P=0.39, T=0.71, A=0, V=0, G=0.74, I=0, F=0, Y=0.20, C=2.75, H=0.58,
           Q=0.89, N=1.33, K=0.33, D=1.38, E=0.92, M=0, W=0.13)
_GP = dict(S=9.2, R=10.5, L=4.9, P=8.0, T=8.6, A=8.1, V=5.9, G=9.0, I=5.2, F=5.2, Y=6.2, C=5.5, H=10.4,
           Q=10.5, N=11.6, K=11.3, D=13.0, E=12.3, M=5.7, W=5.4)
_GV = dict(S=32, R=124, L=111, P=32.5, T=61, A=31, V=84, G=3, I=111, F=132, Y=136, C=55, H=96,
           Q=85, N=56, K=119, D=54, E=83, M=105, W=170)


def grantham(a, b):
    return (1.833 * (_GC[a] - _GC[b]) ** 2 + 0.1018 * (_GP[a] - _GP[b]) ** 2
            + 0.000399 * (_GV[a] - _GV[b]) ** 2) ** 0.5 * 50.723


# ----------------------------------------------------------------------------- loading
def load_external(genes, cache):
    ups = {g: json.load(open(f"{cache}/up_{g}.json")) for g in genes}
    am_mat, pls = {}, {}

    def _add(acc, variants, scores):
        v = pd.Series(variants).str
        d = pd.DataFrame({"ref": v[0], "pos": v[1:-1].astype(int), "alt": v[-1], "s": np.asarray(scores)})
        am_mat[acc] = (d.pivot_table(index="pos", columns="alt", values="s"), d.groupby("pos").ref.first())

    for acc in sorted({u["acc"] for u in ups.values() if u}):
        p = f"{cache}/am_{acc}.csv"
        if os.path.exists(p):
            df = pd.read_csv(p)
            if len(df):
                _add(acc, df.protein_variant, df.am_pathogenicity)
        pp = f"{cache}/pl_{acc}.json"
        pls[acc] = json.load(open(pp)) if os.path.exists(pp) else []
    extra = f"{cache}/am_missing.csv.gz"  # long proteins, from the full AlphaMissense release
    if os.path.exists(extra):
        for acc, df in pd.read_csv(extra).groupby("uniprot_id"):
            _add(acc, df.protein_variant.values, df.am_pathogenicity.values)
    return ups, am_mat, pls


# ----------------------------------------------------------------------------- realignment
def candidate_offsets(all_variants, ups, max_shift=80):
    cand = {}
    for gene, sub in all_variants.groupby("gene"):
        seq = ups[gene]["seq"]
        pos, ref = sub.position.values, sub.ref_aa.values
        score = {}
        for k in range(-max_shift, max_shift + 1):
            q = pos + k
            ok = (q >= 1) & (q <= len(seq))
            score[k] = np.mean([ok[i] and seq[q[i] - 1] == r for i, r in enumerate(ref)])
        order = sorted(score, key=lambda k: -score[k])
        ks = [k for k in order if score[k] >= 0.10 or k == 0][:4]
        cand[gene] = [0] + [k for k in ks if k != 0]
    return cand


def realign(df, ups, cand):
    df = df.copy()
    new = []
    for gene, p, r in zip(df.gene, df.position, df.ref_aa):
        seq, out = ups[gene]["seq"], p
        for k in cand[gene]:
            q = p + k
            if 1 <= q <= len(seq) and seq[q - 1] == r:
                out = q
                break
        new.append(out)
    df["position"] = new
    return df


# ----------------------------------------------------------------------------- features
def base_features(df, ups, am_mat, pls):
    rows = []
    for gene, sub in df.groupby("gene"):
        u = ups[gene]
        acc, seq = u["acc"], u["seq"]
        L = len(seq)
        piv, refs = am_mat.get(acc, (None, None))
        pl = np.array(pls.get(acc) or [], dtype=float)
        if piv is not None:
            posmean = piv.mean(axis=1)
            gene_mean = float(np.nanmean(piv.values))
            gene_fracp = float(np.nanmean(piv.values > 0.564))
            pm_roll = posmean.reindex(range(1, L + 1)).rolling(11, center=True, min_periods=1).mean()
        for r in sub.itertuples():
            p = r.position
            f = {"Id": r.Id, "L": L, "relpos": p / L, "ref_match": int(p <= L and seq[p - 1] == r.ref_aa),
                 "blosum": BLOSUM.get((r.ref_aa, r.alt_aa), np.nan), "grantham": grantham(r.ref_aa, r.alt_aa),
                 "dhyd": HYD[r.alt_aa] - HYD[r.ref_aa], "dvol": VOL[r.alt_aa] - VOL[r.ref_aa],
                 "dchg": CHG.get(r.alt_aa, 0) - CHG.get(r.ref_aa, 0),
                 "ref": AA.index(r.ref_aa), "alt": AA.index(r.alt_aa)}
            if piv is not None and p in piv.index:
                row = piv.loc[p]
                f.update(am=row.get(r.alt_aa, np.nan), am_posmean=posmean.at[p], am_posmax=row.max(),
                         am_posmin=row.min(), am_win=pm_roll.get(p, np.nan),
                         am_ref_match=int(refs.get(p) == r.ref_aa),
                         am_rank_in_pos=row.rank(pct=True).get(r.alt_aa, np.nan))
            else:
                f.update({k: np.nan for k in ["am", "am_posmean", "am_posmax", "am_posmin", "am_win",
                                              "am_ref_match", "am_rank_in_pos"]})
            f["am_gene_mean"] = gene_mean if piv is not None else np.nan
            f["am_gene_fracp"] = gene_fracp if piv is not None else np.nan
            if len(pl) >= p:
                f["plddt"], f["plddt_win"] = pl[p - 1], pl[max(0, p - 6):p + 5].mean()
            else:
                f["plddt"] = f["plddt_win"] = np.nan
            f["gene_mean_plddt"] = pl.mean() if len(pl) else np.nan
            rows.append(f)
    return df[["Id"]].merge(pd.DataFrame(rows), on="Id", how="left")


def neighbour_features(X, df, ups, am_mat):
    X = X.copy()
    cache, cols = {}, {k: [] for k in ["am_nb1", "am_nb2", "am_win5", "am_win21", "am_diff_pos", "am_z_gene"]}
    for gene, p, am in zip(df.gene, df.position, X.am):
        acc = ups[gene]["acc"]
        if acc not in am_mat:
            for k in cols:
                cols[k].append(np.nan)
            continue
        if acc not in cache:
            piv = am_mat[acc][0]
            s = piv.mean(axis=1)
            full = s.reindex(range(1, int(s.index.max()) + 1))
            cache[acc] = (full, full.rolling(5, center=True, min_periods=1).mean(),
                          full.rolling(21, center=True, min_periods=1).mean(),
                          float(np.nanmean(piv.values)), float(np.nanstd(piv.values)))
        full, w5, w21, gm, gs = cache[acc]
        cols["am_nb1"].append(np.nanmean([full.get(p - 1, np.nan), full.get(p + 1, np.nan)]))
        cols["am_nb2"].append(np.nanmean([full.get(p - 2, np.nan), full.get(p + 2, np.nan)]))
        cols["am_win5"].append(w5.get(p, np.nan))
        cols["am_win21"].append(w21.get(p, np.nan))
        cols["am_diff_pos"].append(am - full.get(p, np.nan))
        cols["am_z_gene"].append((am - gm) / gs if gs > 0 else np.nan)
    for k, v in cols.items():
        X[k] = v
    return X


def hotspot_features(X, df_original, df_aligned):
    """Counts of variants at the same residue / within +-10 residues in the same file (no labels)."""
    X = X.copy()
    key = df_original.gene + "_" + df_original.position.astype(str)
    X["n_at_pos"] = key.map(key.value_counts()).values
    dens = {}
    for gene, sub in df_aligned.groupby("gene"):
        pos = np.sort(sub.position.values)
        for i, p in zip(sub.index, sub.position.values):
            dens[i] = np.searchsorted(pos, p + 10, "right") - np.searchsorted(pos, p - 10, "left")
    X["dens10"] = [dens[i] for i in df_aligned.index]
    X["dens10_norm"] = X["dens10"] / df_aligned.gene.map(df_aligned.gene.value_counts()).values
    return X


def gene_file_features(X, df):
    """How damaging the variants listed for this gene look overall (AlphaMissense), and where this
    variant ranks among them. Computed per gene inside each file, from features only (no labels):
    a gene whose listed variants are mostly predicted damaging is a gene where ClinVar holds many
    pathogenic entries, which generalises the host's 'gene name' signal to unseen genes."""
    X = X.copy()
    am, grp = pd.Series(X.am.values), pd.Series(df.gene.values)
    X["gf_am_mean"] = am.groupby(grp).transform("mean").values
    X["gf_am_frac"] = (am > 0.564).groupby(grp).transform("mean").values
    X["gf_am_rel"] = X.am.values - X["gf_am_mean"].values
    X["gf_am_rank"] = am.groupby(grp).rank(pct=True).values
    return X


GNOMAD_COLS = ["mis_z", "oe_mis", "oe_mis_upper", "lof_z", "oe_lof_upper", "pli"]


def gnomad_features(X, df, cache):
    """gnomAD v4 gene constraint (population intolerance to missense / loss of function)."""
    X = X.copy()
    p = f"{cache}/gnomad_constraint.csv"
    if not os.path.exists(p):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "gnomad_constraint.csv")
    gc = pd.read_csv(p).set_index("gene")
    for c in GNOMAD_COLS:
        X["gn_" + c] = df.gene.map(gc[c]).values
    return X


BASE = ["L", "relpos", "ref_match", "blosum", "grantham", "dhyd", "dvol", "dchg", "ref", "alt",
        "am", "am_posmean", "am_posmax", "am_posmin", "am_win", "am_ref_match", "am_rank_in_pos",
        "am_gene_mean", "am_gene_fracp", "plddt", "plddt_win", "gene_mean_plddt"]
NEIGHBOUR = ["am_nb1", "am_nb2", "am_win5", "am_win21", "am_diff_pos", "am_z_gene"]
HOTSPOT = ["n_at_pos", "dens10", "dens10_norm"]
GENE_FILE = ["gf_am_mean", "gf_am_frac", "gf_am_rel", "gf_am_rank"]
GNOMAD = ["gn_" + c for c in GNOMAD_COLS]
SUBSTITUTION_ONLY = ["blosum", "grantham", "dhyd", "dvol", "dchg", "ref", "alt", "relpos", "L", "ref_match"]


def make_features(train, test, cache):
    genes = sorted(set(train.gene) | set(test.gene))
    ups, am_mat, pls = load_external(genes, cache)
    cand = candidate_offsets(pd.concat([train, test])[["gene", "position", "ref_aa"]], ups)
    out = []
    for df in (train, test):
        al = realign(df, ups, cand)
        X = base_features(al, ups, am_mat, pls)
        X = neighbour_features(X, al, ups, am_mat)
        X = hotspot_features(X, df, al)
        X = gene_file_features(X, al)
        X = gnomad_features(X, al, cache)
        out.append(X)
    return out
