#!/usr/bin/env python3
"""BCFP <-> chemfp (>= 5.2b2): is the shared data format lossless, and does Sort&Slice + OOV
survive the trip?  Run:  python benchmarks/chemfp_sortslice_eval.py --data cleaned_BBBP.csv

Part A  format      BCFP count fingerprints through chemfp's CountFingerprint and FPC text format,
                    compared feature-by-feature with bcfp's own sparse dicts.
Part B  method      Sort&Slice + OOV rebuilt from chemfp CountFingerprints only, compared with
                    FingerprintGenerator.sortslice_fit / sortslice_transform.
Part C  search      how well each fixed-width representation reproduces the nearest neighbours of
                    the exact (unfolded) count Tanimoto. The vocabulary is fitted on the database
                    only; queries are held out.
"""
import argparse
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import sparse

import chemfp
from chemfp import countops

from bcfp import FingerprintGenerator
from bcfp.fingerprints import remix_key

HASHES = ("rdkit_native", "xxhash", "blake3")
KINDS = {"bcfp": "BCFPCount", "ecfp": "BCFP-ECFPCount"}


def load_mols(path):
    RDLogger.DisableLog("rdApp.*")
    frame = pd.read_csv(path)
    column = "SMILES" if "SMILES" in frame.columns else "smiles"
    mols = [Chem.MolFromSmiles(s) for s in frame[column]]
    return [m for m in mols if m is not None and m.GetNumBonds() > 0]


# ------------------------------------------------------------------ Part A
def part_a(mols, workdir):
    print("\n== Part A: format ==")
    rows = []
    for kind, family in KINDS.items():
        for hash_func in HASHES:
            fptype = chemfp.get_fingerprint_type(f"{family} hash={hash_func}")
            gen = FingerprintGenerator(hash_func, kind, radius=2, use_counts=True)
            path = f"{workdir}/{family}_{hash_func}.fpc"
            max_key = n_features = 0
            native = []
            with chemfp.open_count_fingerprint_writer(path, metadata=fptype.get_metadata()) as writer:
                for i, mol in enumerate(mols):
                    fp = fptype.compute_fingerprint(mol)
                    writer.write_count_fingerprint(f"m{i}", fp)
                    native.append(gen.generate_sparse(mol))
            in_memory_bad = file_bad = 0
            reader = chemfp.read_count_fingerprints(path)
            type_line = reader.metadata.type
            for i, (record_id, fp) in enumerate(reader):
                expected = sorted(native[i].items())
                file_bad += (record_id != f"m{i}") or (list(fp) != expected)
                in_memory_bad += list(fptype.compute_fingerprint(mols[i])) != expected
                if expected:
                    max_key = max(max_key, expected[-1][0])
                n_features += len(expected)
            rows.append(dict(family=family, hash=hash_func, molecules=len(mols),
                             features=n_features, max_key_bits=max_key.bit_length(),
                             in_memory_mismatch=in_memory_bad, fpc_file_mismatch=file_bad,
                             type_line=type_line))
    frame = pd.DataFrame(rows)
    print(frame.drop(columns="type_line").to_string(index=False))
    print("FPC #type line example:", rows[0]["type_line"])

    # Does chemfp's own RDKit Morgan count type give the same features as BCFP's ECFP?
    ours = chemfp.get_fingerprint_type("BCFP-ECFPCount hash=rdkit_native useChirality=0")
    theirs = chemfp.get_fingerprint_type("RDKit-MorganCount radius=2")
    same = sum(list(ours.compute_fingerprint(m)) == list(theirs.compute_fingerprint(m)) for m in mols)
    print(f"BCFP-ECFPCount(rdkit_native, useChirality=0) == {theirs.get_type()}: {same}/{len(mols)}")

    # chemfp's modulo fold of a BCFP count fingerprint vs bcfp's own folded bytes
    count_type = chemfp.get_fingerprint_type("BCFPCount")
    binary_type = chemfp.get_fingerprint_type("BCFP fpSize=2048")
    same = sum(countops.create_folded_bytes(count_type.compute_fingerprint(m), 2048)
               == binary_type.compute_fingerprint(m) for m in mols)
    print(f"countops.create_folded_bytes(BCFPCount, 2048) == BCFP fpSize=2048 bytes: {same}/{len(mols)}")
    return frame


# ------------------------------------------------------------------ Part B
def chemfp_sortslice_fit(count_fps, top_k, min_df=2):
    """Sort&Slice vocabulary from chemfp CountFingerprints only (document frequency, then total)."""
    df, tf = Counter(), Counter()
    for fp in count_fps:
        for index, count in fp:
            df[index] += 1
            tf[index] += count
    keys = [k for k, c in df.items() if c >= min_df]
    keys.sort(key=lambda k: (df[k], tf[k], k), reverse=True)
    return keys[:top_k]


def chemfp_sortslice_transform(fp, key2col, oov_col):
    """One CountFingerprint in vocabulary space: feature index = column, last index = OOV bucket."""
    out = Counter()
    for index, count in fp:
        col = key2col.get(index, oov_col)
        if col is not None:
            out[col] += count
    return countops.count_from_dict(out)


def part_b(mols, top_k=2047):
    print("\n== Part B: Sort&Slice + OOV rebuilt in chemfp ==")
    rng = random.Random(0)
    order = list(range(len(mols)))
    rng.shuffle(order)
    n_train = int(0.8 * len(order))
    train, test = np.array(order[:n_train]), np.array(order[n_train:])
    rows = []
    for kind, family in KINDS.items():
        gen = FingerprintGenerator("rdkit_native", kind, radius=2, use_counts=True)
        native = [gen.generate_sparse(m) for m in mols]
        vocab, key2col = FingerprintGenerator.sortslice_fit(native, train, top_k=top_k)
        expected = FingerprintGenerator.sortslice_transform(
            native, np.arange(len(mols)), key2col, use_counts=True, add_oov_bucket=True)

        fptype = chemfp.get_fingerprint_type(family)
        fps = [fptype.compute_fingerprint(m) for m in mols]
        vocab_chemfp = chemfp_sortslice_fit([fps[i] for i in train], top_k)
        key2col_chemfp = {k: j for j, k in enumerate(vocab_chemfp)}
        oov = len(vocab_chemfp)
        bad_rows = bad_roundtrip = 0
        for i, fp in enumerate(fps):
            ss = chemfp_sortslice_transform(fp, key2col_chemfp, oov)
            dense = np.zeros(oov + 1, dtype=np.int64)
            for index, count in ss:
                dense[index] = count
            bad_rows += not np.array_equal(dense, expected[i])
            bad_roundtrip += list(countops.parse_fpc(countops.create_fpcstring(ss))) != list(ss)
        rows.append(dict(family=family, train=len(train), test=len(test),
                         vocabulary=len(vocab), vocab_identical=vocab == vocab_chemfp,
                         rows_differing=bad_rows, fpc_roundtrip_differing=bad_roundtrip,
                         oov_share_train=float(expected[train, -1].sum() / expected[train].sum()),
                         oov_share_test=float(expected[test, -1].sum() / expected[test].sum())))
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    return frame


# ------------------------------------------------------------------ Part C
def unary(dicts, width):
    """(key, count c) -> c unit features, so that A @ B.T is the multiset intersection size."""
    rows, cols = [], []
    max_count = max((c for d in dicts for c in d.values()), default=1)
    for r, d in enumerate(dicts):
        for k, c in d.items():
            for t in range(c):
                rows.append(r)
                cols.append(k * max_count + t)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(dicts), width * max_count))


def tanimoto(query_dicts, target_dicts, width):
    both = unary(query_dicts + target_dicts, width)
    q, t = both[: len(query_dicts)], both[len(query_dicts):]
    inter = np.asarray((q @ t.T).todense(), dtype=np.float64)
    q_total = np.asarray(q.sum(1)).ravel()[:, None]
    t_total = np.asarray(t.sum(1)).ravel()[None, :]
    union = q_total + t_total - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def renumber(dicts):
    ids = {}
    out = [{ids.setdefault(k, len(ids)): c for k, c in d.items()} for d in dicts]
    return out, max(len(ids), 1)


def fold(dicts, width, mapper):
    out = []
    for d in dicts:
        folded = Counter()
        for k, c in d.items():
            col = mapper(k)
            if col is not None:
                folded[col] += c
        out.append(dict(folded))
    return out


def part_c(mols, widths, seeds, top_n=10):
    print("\n== Part C: nearest-neighbour fidelity vs exact count Tanimoto ==")
    records = []
    for kind in KINDS:
        gen = FingerprintGenerator("rdkit_native", kind, radius=2, use_counts=True)
        native = [gen.generate_sparse(m) for m in mols]
        for seed in seeds:
            order = list(range(len(mols)))
            random.Random(seed).shuffle(order)
            n_db = int(0.8 * len(order))
            db, queries = order[:n_db], order[n_db:]
            q_native, t_native = [native[i] for i in queries], [native[i] for i in db]
            exact_dicts, exact_width = renumber(q_native + t_native)
            exact = tanimoto(exact_dicts[: len(queries)], exact_dicts[len(queries):], exact_width)
            if seed == seeds[0]:  # tie the numpy Tanimoto to chemfp's own implementation
                fptype = chemfp.get_fingerprint_type(KINDS[kind])
                rng = random.Random(1)
                worst = 0.0
                for _ in range(500):
                    a, b = rng.randrange(len(queries)), rng.randrange(len(db))
                    ref = countops.count_tanimoto(fptype.compute_fingerprint(mols[queries[a]]),
                                                  fptype.compute_fingerprint(mols[db[b]]))
                    worst = max(worst, abs(ref - exact[a, b]))
                print(f"{kind}: max |numpy - chemfp.count_tanimoto| over 500 pairs = {worst:.2e}")
            true_top = np.argsort(-exact, axis=1, kind="stable")[:, :top_n]
            true_nn = true_top[:, 0]
            for width in widths:
                vocab_oov, _ = FingerprintGenerator.sortslice_fit(native, np.array(db), top_k=width - 1)
                vocab_full, _ = FingerprintGenerator.sortslice_fit(native, np.array(db), top_k=width)
                col_oov = {k: j for j, k in enumerate(vocab_oov)}
                col_full = {k: j for j, k in enumerate(vocab_full)}
                schemes = {
                    "modulo fold (key % W)": lambda k: k % width,
                    "remix fold (splitmix64 % W)": lambda k: remix_key(k) % width,
                    "Sort&Slice top-W, rest dropped": col_full.get,
                    "Sort&Slice top-(W-1) + OOV bucket": lambda k: col_oov.get(k, width - 1),
                }
                for name, mapper in schemes.items():
                    approx = tanimoto(fold(q_native, width, mapper), fold(t_native, width, mapper), width)
                    top = np.argsort(-approx, axis=1, kind="stable")[:, :top_n]
                    recall = np.mean([len(set(a) & set(b)) / top_n for a, b in zip(top, true_top)])
                    error = approx - exact
                    records.append(dict(
                        kind=kind, seed=seed, width=width, scheme=name,
                        recall_at_10=recall, top1_same=float(np.mean(top[:, 0] == true_nn)),
                        mean_error=float(error.mean()), mean_abs_error=float(np.abs(error).mean()),
                        mean_abs_error_top=float(np.abs(np.take_along_axis(error, true_top, 1)).mean())))
    frame = pd.DataFrame(records)
    summary = (frame.groupby(["kind", "width", "scheme"], sort=False)
               .agg(recall_at_10=("recall_at_10", "mean"), recall_min=("recall_at_10", "min"),
                    recall_max=("recall_at_10", "max"), top1_same=("top1_same", "mean"),
                    mean_error=("mean_error", "mean"), mean_abs_error=("mean_abs_error", "mean"),
                    mae_true_top10=("mean_abs_error_top", "mean")).reset_index())
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print(summary.to_string(index=False))
    return frame, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="csv with a SMILES column")
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--widths", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    mols = load_mols(args.data)
    print("chemfp", chemfp.__version__, "| molecules", len(mols))
    format_frame = part_a(mols, args.workdir)
    method_frame = part_b(mols)
    search_frame, search_summary = part_c(mols, args.widths, args.seeds)
    format_frame.to_csv(f"{args.workdir}/chemfp_eval_format.csv", index=False)
    method_frame.to_csv(f"{args.workdir}/chemfp_eval_sortslice_reproduction.csv", index=False)
    search_frame.to_csv(f"{args.workdir}/chemfp_eval_search_per_seed.csv", index=False)
    search_summary.to_csv(f"{args.workdir}/chemfp_eval_search_summary.csv", index=False)
    json.dump(dict(chemfp=chemfp.__version__, molecules=len(mols), widths=args.widths,
                   seeds=args.seeds), open(f"{args.workdir}/chemfp_eval_meta.json", "w"))


if __name__ == "__main__":
    main()
