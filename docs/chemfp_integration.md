# BCFP in chemfp 5.2b2: what works, how fast, and where Sort&Slice + OOV fits

Tested with chemfp 5.2b2, RDKit 2026.09.2, bcfp 2.1.0, Python 3.12 on Linux x86_64
(Intel i9-14900KF). Data: BBBP, 4,091 molecules, mean 24.9 heavy atoms. Scripts:
[`benchmarks/chemfp_sortslice_eval.py`](../benchmarks/chemfp_sortslice_eval.py) and
[`benchmarks/chemfp_speed.py`](../benchmarks/chemfp_speed.py).

## Summary

1. **The data format needs no change.** BCFP count fingerprints go through chemfp's
   `CountFingerprint` and the FPC text format with zero differences on 4,091 molecules, for both
   kinds and all three hashes.
2. **chemfp can integrate BCFP, including Sort&Slice + OOV.** The four BCFP families install as a
   chemfp plug-in. Sort&Slice + OOV also works as a chemfp count type whose parameter is a saved
   vocabulary file (prototype, exact match with bcfp).
3. **Sort&Slice + OOV is a machine-learning representation, not a search one.** It gives the best
   BBBP models (+0.0145 AUROC, see [binning_benchmark.md](binning_benchmark.md)), but it recovers
   only 59% of the true 10 nearest neighbours at 2048 columns, against 89% for plain modulo folding.
4. **chemfp adds no measurable cost to generation.** BCFP through chemfp runs at 12,600
   molecules/s, the same as bcfp's own packed-buffer call.
5. **No macOS build of chemfp 5.2b2 is published.** The package index has Linux x86_64 wheels only.

## 1. What works

| capability | status | note |
|---|---|---|
| `generate_chemfp_count_fingerprint()` | works after the fix | 5.2b2 renamed `CountFingerprint.from_buffer_<layout>` to `countops.count_from_features_<layout>`; bcfp now tries the new name, then the 5.2b1 one |
| Binary types `BCFP`, `BCFP-ECFP` (entry points) | works | found by `chemfp.get_fingerprint_type`, `chemfp type`, `rdkit2fps` |
| Count types `BCFPCount`, `BCFP-ECFPCount` (entry points) | works | found by `chemfp rdkit2fpc`; the group must be `chemfp.rdkit.count_types` |
| FPS write/read, in-memory arena, `simsearch` | works | theobromine is the top hit for a caffeine query (0.595) |
| FPC write/read | works | lossless, see section 2 |
| `countops.count_tanimoto` on BCFP counts | works | equals an independent NumPy multiset Tanimoto on 500 pairs (max difference 0) |
| Sort&Slice + OOV as a chemfp count type | works as a prototype | section 3 |
| FPB files | not tested | refused without a licence key ("base license") |
| Similarity search on count fingerprints | not available in chemfp 5.2b2 | `simsearch` does not read `.fpc`; counts must first be folded to binary (`fpc2fps`) |
| macOS | not available | no wheel or source for 5.x on `chemfp.com/packages` |

Two problems in the 5.2b2 documentation chapter on the type registry:

- It names the count entry-point groups `chemfp.rdkit_count.types` and `chemfp.cdk_count.types`.
  chemfp 5.2b2 reads `chemfp.rdkit.count_types` and `chemfp.cdk.count_types`. Entries in the
  documented group are ignored without a message.
- A type must be registered as a default instance, and `add_type` rejects `num_bits = 0`. A type
  whose size comes from a required parameter (a vocabulary) therefore needs a placeholder size.

## 2. Is the shared data format correct?

Each row is one BCFP count family with one hash. **features** is the total number of
(key, count) records over the 4,091 molecules. **max key bits** is the size of the largest key.
The two **mismatch** columns count molecules whose chemfp fingerprint differs from bcfp's own
sparse dictionary: once in memory, once after writing an FPC file and reading it back. Zero means
identical.

| family | hash | features | max key bits | in-memory mismatch | FPC file mismatch |
|---|---|---:|---:|---:|---:|
| `BCFPCount` | rdkit_native | 238,661 | 32 | 0 | 0 |
| `BCFPCount` | xxhash | 238,661 | 32 | 0 | 0 |
| `BCFPCount` | blake3 | 238,661 | 32 | 0 | 0 |
| `BCFP-ECFPCount` | rdkit_native | 182,106 | 32 | 0 | 0 |
| `BCFP-ECFPCount` | xxhash | 198,863 | 32 | 0 | 0 |
| `BCFP-ECFPCount` | blake3 | 198,863 | 32 | 0 | 0 |

Two further checks tie bcfp's output to chemfp's own methods:

- `BCFP-ECFPCount hash=rdkit_native useChirality=0` equals chemfp's `RDKit-MorganCount/2 radius=2`
  on 4,091 of 4,091 molecules. bcfp's ECFP is a faithful reproduction of the RDKit Morgan count
  fingerprint as chemfp computes it.
- `countops.create_folded_bytes(BCFPCount, 2048)` equals the bytes of `BCFP fpSize=2048` on 4,091 of
  4,091 molecules. bcfp's binary folding (`key % fpSize`, bit 0 = least-significant bit of byte 0)
  is the same as chemfp's.

The keys fit in 32 bits, so all three buffer layouts (`32_32`, `64_32_packed`, `64_32`) are
lossless. The BCFP count types declare 2^32 features; chemfp's RDKit count types declare 2^64 − 1.

## 3. Sort&Slice + OOV inside chemfp

Sort&Slice keeps the most frequent training keys as columns. The OOV ("out of vocabulary") bucket
is one extra column that sums the counts of every other key.

**Reproduction.** The vocabulary and the transformed fingerprints were rebuilt from chemfp
`CountFingerprint` objects only, then compared with `FingerprintGenerator.sortslice_fit` and
`sortslice_transform`. Vocabulary: top 2,047 keys fitted on 3,272 training molecules; 819 held out.
**rows differing** counts molecules whose 2,048-column vector differs from bcfp's. **OOV share** is
the fraction of all counts that land in the OOV column.

| family | vocabulary identical | rows differing | FPC round-trip differing | OOV share, train | OOV share, held out |
|---|---|---:|---:|---:|---:|
| `BCFPCount` | yes | 0 | 0 | 29.7% | 30.7% |
| `BCFP-ECFPCount` | yes | 0 | 0 | 14.9% | 16.0% |

**As a chemfp type.** The prototype `BCFP-SortSliceCount/1 vocab=<file>` (in
`benchmarks/chemfp_speed.py`) loads a saved vocabulary and returns a count fingerprint whose
feature index is the column number, with the OOV bucket last. It matches bcfp on 4,091 of 4,091
molecules and works from the command line:

```
$ echo "CC(O)c1ccccc1 a" | chemfp -m .chemfp_speed rdkit2fpc \
      --type "BCFP-SortSliceCount vocab=bcfp_r2_top2047.vocab.json" --no-date
#FPC1
#num_bits=2048
#type=BCFP-SortSliceCount/1 vocab=bcfp_r2_top2047.vocab.json
0:6,1:4,3,5,6,8:2,14,15,37,42,346,389,553,906,2047:4	a
```

One design point is open: the type string holds a file path, so two files with the same name and
different contents give the same type string. A content hash of the vocabulary in the type string
would make it self-describing.

**Search fidelity.** chemfp is mainly a similarity-search tool, so this asks how well each
fixed-width representation reproduces the neighbours of the exact, unfolded count Tanimoto.
Database: 80% of BBBP; queries: the other 20%; vocabulary fitted on the database only; mean of 5
random splits (the range over splits is under ±0.01 on every recall).

**recall@10** is the fraction of the true 10 nearest neighbours found in the approximate top 10
(1.0 = perfect). **same top hit** is the fraction of queries whose nearest neighbour is unchanged.
**score error** is the mean absolute difference from the exact Tanimoto over all query–database
pairs; every scheme only overestimates, so this is also the bias.

Bond-centered (BCFP) counts, 2048 columns:

| scheme | recall@10 | same top hit | score error |
|---|---:|---:|---:|
| remix fold (`splitmix64(key) % W`) | 0.898 | 0.941 | 0.010 |
| modulo fold (`key % W`) | 0.894 | 0.934 | 0.010 |
| Sort&Slice top-W, rest dropped | 0.776 | 0.710 | 0.036 |
| Sort&Slice top-(W−1) + OOV bucket | 0.588 | 0.612 | 0.141 |

recall@10 at the other widths, for both kinds:

| kind | scheme | 1024 | 2048 | 4096 |
|---|---|---:|---:|---:|
| BCFP | modulo fold | 0.845 | 0.894 | 0.932 |
| BCFP | remix fold | 0.849 | 0.898 | 0.931 |
| BCFP | Sort&Slice, rest dropped | 0.733 | 0.776 | 0.807 |
| BCFP | Sort&Slice + OOV | 0.556 | 0.588 | 0.612 |
| ECFP | modulo fold | 0.877 | 0.911 | 0.952 |
| ECFP | remix fold | 0.884 | 0.921 | 0.948 |
| ECFP | Sort&Slice, rest dropped | 0.823 | 0.849 | 0.869 |
| ECFP | Sort&Slice + OOV | 0.688 | 0.704 | 0.722 |

Why: the OOV column holds 30% of a BCFP molecule's counts. In a Tanimoto, two molecules "share"
whatever both put in that column, although the underlying rare keys are different. Rare keys are
what separates close analogues, so merging them inflates every score (+0.14) and reorders the top
of the list. Dropping the rare keys instead is less harmful but still loses them.

So the two uses want different representations:

| use | representation | evidence |
|---|---|---|
| model features (XGBoost on BBBP) | Sort&Slice + 1 OOV bucket | AUROC 0.8522 vs 0.8346 for native `% 2048` ([binning_benchmark.md](binning_benchmark.md)) |
| similarity search in chemfp | folded binary or count (`BCFP`, `BCFPCount`) | recall@10 0.894 vs 0.588 at 2048 (this page) |

The search result is measured on BBBP only.

## 4. Speed

Best of 3 runs over the 4,091 molecules, in one Python process. **per second** is items per
second (molecules, fingerprints, or pairs); **µs each** is the time for one item.

Generation (one thread):

| what | per second | µs each |
|---|---:|---:|
| chemfp `RDKit-MorganCount radius=2` (reference) | 52,340 | 19.1 |
| chemfp `RDKit-Morgan fpSize=2048 radius=2` (reference) | 45,821 | 21.8 |
| chemfp `RDKit-AtomPairCount` (reference) | 24,766 | 40.4 |
| chemfp `BCFP-ECFP` | 18,255 | 54.8 |
| chemfp `BCFP-ECFPCount` | 17,629 | 56.7 |
| chemfp `BCFP` | 13,356 | 74.9 |
| chemfp `BCFPCount` | 12,642 | 79.1 |
| bcfp native, BCFP packed count buffer | 12,813 | 78.0 |
| bcfp native, BCFP sparse dict | 12,467 | 80.2 |
| chemfp `BCFP-SortSliceCount` (prototype, 2047 + OOV) | 10,566 | 94.6 |
| chemfp `RDKit-Fingerprint` (reference) | 1,521 | 657.3 |

- **chemfp's wrapper is free.** `BCFPCount` through chemfp takes 79.1 µs; bcfp's own buffer call
  takes 78.0 µs.
- **Hash choice:** xxhash is within 3% of rdkit_native for BCFP; blake3 is 24% slower (103.0 vs
  78.0 µs).

The table above was measured before the binding change described next, and the BCFP rows in it
are 3-4 times the RDKit Morgan rows. Most of that was the Python binding, not the fingerprint:

- every `Mol` was serialised with `ToBinary()` and rebuilt in C++ with `molFromPickle`;
- rings were perceived again on every molecule, although only ring membership is read;
- with chirality on (bcfp's default; chemfp's RDKit Morgan types run with it off), both happened
  on a private copy even for molecules with no stereo mark.

The binding now reads the molecule in place whenever the fingerprint code will not write to it:
always with chirality off, and with chirality on when stereo is already perceived and the molecule
has no chiral tag, CIP label, bond stereo or bond direction. Otherwise it takes a C++ copy and
perceives rings and stereo on it as before. This needs bcfp built against RDKit's own
Boost.Python (found automatically in a conda environment; `-DBCFP_ZERO_COPY_MOL=OFF` disables
it); without it the pickle path is kept.

Like for like, count fingerprint through chemfp, µs per molecule, one pinned thread, best of 9.
Each row is one molecule set with one chirality setting; the reference is RDKit Morgan with the
same chirality setting, and the last column is BCFP after the change divided by it. The stereo
isomers are 3,363 isomers enumerated from BBBP (2,438 with assigned centres); BBBP itself has no
stereo marks. Script: [`benchmarks/chemfp_speed_like_for_like.py`](../benchmarks/chemfp_speed_like_for_like.py),
results: `benchmarks/chemfp_results/chemfp_speed_like_for_like.csv`.

| molecules | chirality | RDKit Morgan | BCFP before | BCFP after | after / Morgan |
|---|---|---:|---:|---:|---:|
| BBBP | off | 18.5 | 56.9 | 18.5 | 1.0 |
| BBBP | on | 17.1 | 69.4 | 18.8 | 1.1 |
| stereo isomers | off | 19.0 | 56.6 | 18.7 | 1.0 |
| stereo isomers | on | 17.8 | 80.9 | 57.1 | 3.2 |

Outputs are unchanged: 0 differences against the previous build on the 4,091 BBBP molecules plus
the 3,363 isomers, for both kinds, three hashes, chirality on and off, counts and bits. The
"before" column is lower than the first table (69.4 vs 79.1 µs) because this run was pinned to
one core.

The last row is what remains: a molecule with stereo marks and chirality on is still copied, its
rings perceived and its stereo force-assigned. Skipping that changes the fingerprint of 2 of the
3,363 isomers, so it was left as is.

Conversion, files, search:

| what | per second | µs each |
|---|---:|---:|
| packed buffer → `CountFingerprint` (`count_from_features_64_32_packed`) | 8,960,664 | 0.11 |
| dict → `CountFingerprint` (`count_from_dict`) | 427,992 | 2.3 |
| write FPS (2048 bits) | 1,362,192 | 0.7 |
| read FPS into an arena | 1,820,912 | 0.5 |
| write FPC | 942,628 | 1.1 |
| read FPC | 916,822 | 1.1 |
| `countops.count_tanimoto`, one pair per Python call | 2,607,777 | 0.4 |
| chemfp binary 10-nearest, all 4,091 vs all 4,091 | 2.34 billion pairs | 1.7 per query |
| NumPy float32 matrix baseline, same task | 80.7 million pairs | 50.7 per query |

- The packed buffer bcfp emits is the right interface: it converts 21× faster than a dictionary.
- chemfp's binary search is 29× faster than the NumPy baseline on this task. Both used their
  default threading on a 32-thread machine; thread counts were not pinned.

## 5. macOS

chemfp 5.x is distributed as compiled wheels, and `chemfp.com/packages` lists only
`manylinux x86_64` builds for 5.2b2 (Python 3.10–3.15). There is no source package for 5.x there,
so a Mac build cannot be made from what is published. The sample output in the 5.2 documentation
shows macOS paths, so a Mac build exists on the author's side; a macOS arm64 wheel or source access
has to come from him.

Everything on the bcfp side is platform-neutral: the plug-in is pure Python on top of the existing
C++ extension. The chemfp tests in bcfp skip when chemfp is not installed.

## Known bcfp limitation seen during this work

With `use_chirality=True`, only `ecfp/rdkit_native` separates R from S. BCFP (all hashes) and ECFP
with xxhash or blake3 give enantiomers identical fingerprints; they only mark that an atom is a
stereocentre. BCFP does separate E from Z. Tested on three enantiomer pairs and one E/Z pair.
