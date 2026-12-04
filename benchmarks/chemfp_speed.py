#!/usr/bin/env python3
"""Speed of BCFP through chemfp (>= 5.2b2), single thread.

    python benchmarks/chemfp_speed.py --data cleaned_BBBP.csv --workdir out

1. generation   molecules/s for bcfp's native outputs, the BCFP chemfp types, and chemfp's own
                RDKit Morgan types as the reference.
2. conversion   packed buffer -> CountFingerprint vs dict -> CountFingerprint.
3. file I/O     FPS / FPC write and read.
4. search       chemfp binary k-nearest search on a BCFP arena vs a NumPy baseline, and
                countops.count_tanimoto per pair.
5. Sort&Slice   a prototype chemfp count type whose parameter is a saved vocabulary file.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

import chemfp
from chemfp import countops, rdkit_count_types, text_arguments, types

from bcfp import FingerprintGenerator


def best_of(function, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


# ---- prototype: Sort&Slice + OOV as a chemfp count type -------------------------------------
_VOCAB_CACHE = {}


def _load_vocab(path):
    if path not in _VOCAB_CACHE:
        _VOCAB_CACHE[path] = json.load(open(path))
    return _VOCAB_CACHE[path]


def _make_sortslice_fingerprinter(vocab):
    if vocab is None:
        raise NotImplementedError("a vocab=<file> parameter is required")
    spec = _load_vocab(vocab)
    key2col = {int(k): j for j, k in enumerate(spec["keys"])}
    oov = len(key2col)
    generator = FingerprintGenerator(spec["hash"], spec["fp_type"], radius=spec["radius"],
                                     use_counts=True)

    def compute_fingerprint(mol):
        columns = {}
        for key, count in generator.generate_sparse(mol).items():
            col = key2col.get(key, oov)
            columns[col] = columns.get(col, 0) + count
        return countops.count_from_dict(columns)

    return compute_fingerprint


class BCFPSortSliceCount(types.ThreadsafeFingerprinterMixin,
                         rdkit_count_types.RDKitBaseCountFingerprintType):
    """Sort&Slice + OOV count fingerprint: feature index = vocabulary column, last index = OOV.

    * vocab - JSON file written by a Sort&Slice fit (keys, hash, fp_type, radius)
    """
    name = "BCFP-SortSliceCount/1"
    # chemfp registers a default instance, which has no vocabulary yet; it needs a positive size.
    num_bits = 1
    _fingerprint_arguments = text_arguments.FingerprintArguments()
    _fingerprint_arguments.add_argument(
        "vocab", default=None, help="Sort&Slice vocabulary file", decoder=str, metavar="FILE")
    _make_fingerprinter = staticmethod(_make_sortslice_fingerprinter)

    def __init__(self, fingerprint_kwargs=None):
        super().__init__(fingerprint_kwargs)
        vocab = self.fingerprint_kwargs["vocab"]
        if vocab is not None:
            self.num_bits = len(_load_vocab(vocab)["keys"]) + 1


def register_chemfp_types(registry):
    registry.add_type(BCFPSortSliceCount())


# ---------------------------------------------------------------------------------------------
def generation(mols, rows):
    n = len(mols)

    def add(label, function):
        seconds = best_of(lambda: [function(m) for m in mols])
        rows.append(dict(section="generation", what=label, per_second=n / seconds,
                         microseconds_each=1e6 * seconds / n))

    for kind in ("bcfp", "ecfp"):
        for hash_func in ("rdkit_native", "xxhash", "blake3"):
            gen = FingerprintGenerator(hash_func, kind, radius=2, use_counts=True)
            add(f"bcfp native  {kind}/{hash_func}  sparse dict", gen.generate_sparse)
            add(f"bcfp native  {kind}/{hash_func}  packed count buffer", gen.generate_count_buffer)
            add(f"bcfp native  {kind}/{hash_func}  2048-bit bytes", gen.generate_bytes)
    for type_string in ("BCFP", "BCFP hash=xxhash", "BCFP-ECFP", "BCFPCount", "BCFPCount hash=xxhash",
                        "BCFP-ECFPCount", "RDKit-Morgan fpSize=2048 radius=2", "RDKit-MorganCount radius=2",
                        "RDKit-AtomPairCount", "RDKit-Fingerprint"):
        fingerprinter = chemfp.get_fingerprint_type(type_string).make_fingerprinter()
        add(f"chemfp type  {type_string}", fingerprinter)
    add("RDKit only   Mol.ToBinary() (the bcfp boundary cost)", lambda m: m.ToBinary())


def conversion(mols, rows):
    gen = FingerprintGenerator("rdkit_native", "bcfp", radius=2, use_counts=True)
    buffers = [gen.generate_count_buffer(m) for m in mols]
    dicts = [gen.generate_sparse(m) for m in mols]
    n = len(mols)
    for label, function in (
            ("packed buffer -> CountFingerprint (count_from_features_64_32_packed)",
             lambda: [countops.count_from_features_64_32_packed(b) for b in buffers]),
            ("dict -> CountFingerprint (count_from_dict)",
             lambda: [countops.count_from_dict(d) for d in dicts])):
        seconds = best_of(function, 5)
        rows.append(dict(section="conversion", what=label, per_second=n / seconds,
                         microseconds_each=1e6 * seconds / n))


def file_io(mols, rows, workdir):
    n = len(mols)
    binary = chemfp.get_fingerprint_type("BCFP")
    count = chemfp.get_fingerprint_type("BCFPCount")
    binary_fps = [(f"m{i}", binary.compute_fingerprint(m)) for i, m in enumerate(mols)]
    count_fps = [(f"m{i}", count.compute_fingerprint(m)) for i, m in enumerate(mols)]

    def write_fps():
        with chemfp.open_fingerprint_writer(f"{workdir}/speed.fps", metadata=binary.get_metadata()) as w:
            w.write_fingerprints(binary_fps)

    def write_fpc():
        with chemfp.open_count_fingerprint_writer(f"{workdir}/speed.fpc", metadata=count.get_metadata()) as w:
            for record_id, fp in count_fps:
                w.write_count_fingerprint(record_id, fp)

    for label, function in (
            ("write FPS (binary, 2048 bits)", write_fps),
            ("read FPS into an arena", lambda: chemfp.load_fingerprints(f"{workdir}/speed.fps")),
            ("write FPC (count)", write_fpc),
            ("read FPC", lambda: sum(1 for _ in chemfp.read_count_fingerprints(f"{workdir}/speed.fpc")))):
        seconds = best_of(function)
        rows.append(dict(section="file I/O", what=label, per_second=n / seconds,
                         microseconds_each=1e6 * seconds / n))


def search(mols, rows, workdir):
    binary = chemfp.get_fingerprint_type("BCFP")
    arena = chemfp.load_fingerprints(
        ((f"m{i}", binary.compute_fingerprint(m)) for i, m in enumerate(mols)),
        metadata=binary.get_metadata())
    n = len(arena)
    seconds = best_of(lambda: chemfp.simsearch(targets=arena, NxN=True, k=10, progress=False))
    rows.append(dict(section="search", what=f"chemfp binary k=10 nearest, all {n} vs all {n}",
                     per_second=n * n / seconds, microseconds_each=1e6 * seconds / n))

    bits = np.unpackbits(np.frombuffer(b"".join(fp for _, fp in arena), dtype=np.uint8).reshape(n, -1),
                         axis=1).astype(np.float32)

    def numpy_knn():
        inter = bits @ bits.T
        totals = bits.sum(1)
        scores = inter / (totals[:, None] + totals[None, :] - inter)
        np.fill_diagonal(scores, -1)
        return np.argpartition(-scores, 10, axis=1)[:, :10]

    seconds = best_of(numpy_knn)
    rows.append(dict(section="search", what=f"NumPy float32 matmul baseline (multi-threaded BLAS), same task",
                     per_second=n * n / seconds, microseconds_each=1e6 * seconds / n))

    count = chemfp.get_fingerprint_type("BCFPCount")
    fps = [count.compute_fingerprint(m) for m in mols]
    rng = random.Random(0)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(200_000)]
    seconds = best_of(lambda: [countops.count_tanimoto(fps[a], fps[b]) for a, b in pairs])
    rows.append(dict(section="search", what="countops.count_tanimoto, one pair per Python call",
                     per_second=len(pairs) / seconds, microseconds_each=1e6 * seconds / len(pairs)))


def sortslice_type(mols, rows, workdir):
    gen = FingerprintGenerator("rdkit_native", "bcfp", radius=2, use_counts=True)
    native = [gen.generate_sparse(m) for m in mols]
    order = list(range(len(mols)))
    random.Random(0).shuffle(order)
    train = np.array(order[: int(0.8 * len(order))])
    vocab, key2col = FingerprintGenerator.sortslice_fit(native, train, top_k=2047)
    path = f"{workdir}/bcfp_r2_top2047.vocab.json"
    json.dump(dict(keys=vocab, hash="rdkit_native", fp_type="bcfp", radius=2), open(path, "w"))

    register_chemfp_types(types.get_registry())
    fptype = chemfp.get_fingerprint_type(f"BCFP-SortSliceCount vocab={path}")
    expected = FingerprintGenerator.sortslice_transform(
        native, np.arange(len(mols)), key2col, use_counts=True, add_oov_bucket=True)
    fingerprinter = fptype.make_fingerprinter()
    differing = 0
    for i, mol in enumerate(mols):
        dense = np.zeros(fptype.num_bits, dtype=np.int64)
        for index, count in fingerprinter(mol):
            dense[index] = count
        differing += not np.array_equal(dense, expected[i])
    print("\nSort&Slice + OOV as a chemfp type")
    print("  type string :", fptype.get_type())
    print("  num_bits    :", fptype.num_bits)
    print(f"  rows differing from bcfp sortslice_transform: {differing}/{len(mols)}")
    n = len(mols)
    seconds = best_of(lambda: [fingerprinter(m) for m in mols])
    rows.append(dict(section="Sort&Slice type", what="chemfp type  BCFP-SortSliceCount (2047 + OOV)",
                     per_second=n / seconds, microseconds_each=1e6 * seconds / n))
    seconds = best_of(lambda: FingerprintGenerator.sortslice_transform(
        native, np.arange(n), key2col, use_counts=True, add_oov_bucket=True))
    rows.append(dict(section="Sort&Slice type", what="bcfp sortslice_transform only (keys precomputed)",
                     per_second=n / seconds, microseconds_each=1e6 * seconds / n))
    return path, differing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--workdir", default=".")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    frame = pd.read_csv(args.data)
    column = "SMILES" if "SMILES" in frame.columns else "smiles"
    mols = [m for m in (Chem.MolFromSmiles(s) for s in frame[column]) if m is not None and m.GetNumBonds() > 0]
    print("chemfp", chemfp.__version__, "| molecules", len(mols),
          "| mean heavy atoms", round(float(np.mean([m.GetNumAtoms() for m in mols])), 1))
    rows = []
    generation(mols, rows)
    conversion(mols, rows)
    file_io(mols, rows, args.workdir)
    search(mols, rows, args.workdir)
    sortslice_type(mols, rows, args.workdir)
    out = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_colwidth", 90,
                           "display.float_format", "{:,.1f}".format):
        print(out.to_string(index=False))
    out.to_csv(f"{args.workdir}/chemfp_speed.csv", index=False)


if __name__ == "__main__":
    main()
