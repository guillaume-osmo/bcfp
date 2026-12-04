"""Like-for-like generation speed: BCFP vs RDKit Morgan with the same chirality setting.

    python benchmarks/chemfp_speed_like_for_like.py cleaned_BBBP.csv <build label> out.csv

One thread, best of 9 passes over the molecules.  Types are called through chemfp, except the chirality-on RDKit Morgan
reference, which chemfp does not offer.
"""
import csv
import sys
import time

import chemfp
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
TYPES = [
    # chemfp's RDKit-Morgan types have no chirality parameter (always off); the chirality-on
    # reference is RDKit's own generator, called directly.
    ("RDKit-MorganCount", 0, "RDKit-MorganCount radius=2"),
    ("RDKit-MorganCount", 1, "direct:GetSparseCountFingerprint includeChirality=True"),
    ("RDKit-Morgan 2048 bits", 0, "RDKit-Morgan fpSize=2048 radius=2"),
    ("RDKit-Morgan 2048 bits", 1, "direct:GetFingerprint includeChirality=True"),
    ("BCFPCount", 0, "BCFPCount useChirality=0"),
    ("BCFPCount", 1, "BCFPCount useChirality=1"),
    ("BCFP 2048 bits", 0, "BCFP useChirality=0"),
    ("BCFP 2048 bits", 1, "BCFP useChirality=1"),
    ("BCFPCount xxhash", 0, "BCFPCount hash=xxhash useChirality=0"),
    ("BCFPCount blake3", 0, "BCFPCount hash=blake3 useChirality=0"),
    ("BCFP-ECFPCount", 0, "BCFP-ECFPCount useChirality=0"),
    ("BCFP-ECFPCount", 1, "BCFP-ECFPCount useChirality=1"),
]


def main():
    data, label, out = sys.argv[1:4]
    frame = pd.read_csv(data)
    column = "SMILES" if "SMILES" in frame.columns else "smiles"
    mols = [m for m in (Chem.MolFromSmiles(s) for s in frame[column]) if m is not None and m.GetNumBonds() > 0]
    rows = []
    for name, chirality, type_string in TYPES:
        if type_string.startswith("direct:"):
            generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
            fingerprinter = getattr(generator, type_string.split(":")[1].split()[0])
        else:
            fingerprinter = chemfp.get_fingerprint_type(type_string).make_fingerprinter()
        best = float("inf")
        for _ in range(9):
            start = time.perf_counter()
            for mol in mols:
                fingerprinter(mol)
            best = min(best, time.perf_counter() - start)
        rows.append(dict(build=label, fingerprint=name, chirality=chirality, type_string=type_string,
                         molecules=len(mols), microseconds_each=round(1e6 * best / len(mols), 2)))
        print(label, type_string, rows[-1]["microseconds_each"])
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
