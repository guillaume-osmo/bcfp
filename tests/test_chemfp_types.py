"""BCFP as chemfp fingerprint types (chemfp >= 5.2b2 type registry + entry points)."""
import importlib.metadata

import pytest
from rdkit import Chem

from bcfp import FingerprintGenerator

chemfp = pytest.importorskip("chemfp")
pytest.importorskip("chemfp.rdkit_count_types")
if not hasattr(chemfp, "get_fingerprint_family_v2"):
    pytest.skip("the chemfp type registry needs chemfp >= 5.2", allow_module_level=True)

SMILES = "CC(O)c1ccccc1"
FAMILIES = {
    "BCFP": ("chemfp.rdkit.types", "binary", "bcfp"),
    "BCFP-ECFP": ("chemfp.rdkit.types", "binary", "ecfp"),
    "BCFPCount": ("chemfp.rdkit.count_types", "count", "bcfp"),
    "BCFP-ECFPCount": ("chemfp.rdkit.count_types", "count", "ecfp"),
}


@pytest.fixture
def mol():
    return Chem.MolFromSmiles(SMILES)


@pytest.mark.parametrize("family", FAMILIES)
def test_family_is_installed_as_entry_point(family):
    group, ftype, _ = FAMILIES[family]

    assert importlib.metadata.entry_points(group=group, name=family)
    fptype = chemfp.get_fingerprint_type(family)
    assert fptype.name == f"{family}/1"
    assert fptype.ftype == ftype
    assert fptype.toolkit.name == "rdkit"
    assert fptype.software.startswith("bcfp/")


@pytest.mark.parametrize("family", ["BCFP", "BCFP-ECFP"])
@pytest.mark.parametrize("hash_func", ["rdkit_native", "xxhash", "blake3"])
@pytest.mark.parametrize("fp_size", [257, 2048])
def test_binary_type_matches_generator(mol, family, hash_func, fp_size):
    fptype = chemfp.get_fingerprint_type(f"{family} fpSize={fp_size} radius=3 hash={hash_func}")
    gen = FingerprintGenerator(hash_func, FAMILIES[family][2], radius=3, n_bits=fp_size)

    assert fptype.num_bits == fp_size
    assert fptype.compute_fingerprint(mol) == gen.generate_bytes(mol)
    assert fptype.from_smistring(SMILES) == gen.generate_bytes(mol)


@pytest.mark.parametrize("family", ["BCFPCount", "BCFP-ECFPCount"])
@pytest.mark.parametrize("hash_func", ["rdkit_native", "xxhash", "blake3"])
def test_count_type_matches_generator(mol, family, hash_func):
    fptype = chemfp.get_fingerprint_type(f"{family} hash={hash_func}")
    gen = FingerprintGenerator(hash_func, FAMILIES[family][2], radius=2, use_counts=True)

    assert list(fptype.compute_fingerprint(mol)) == sorted(gen.generate_sparse(mol).items())


def test_type_string_is_canonical_and_round_trips():
    fptype = chemfp.get_fingerprint_type("BCFP")

    assert fptype.get_type() == "BCFP/1 fpSize=2048 radius=2 hash=rdkit_native useChirality=1"
    assert chemfp.get_fingerprint_type(fptype.get_type()).get_type() == fptype.get_type()


def test_chirality_parameter_changes_the_fingerprint():
    # E/Z is used because BCFP's useChirality only marks a tetrahedral centre as "is a
    # stereocentre": R and S get the same bond-centered features (bcfp 2.1.0 behaviour).
    with_chirality = chemfp.get_fingerprint_type("BCFPCount useChirality=1")
    without = chemfp.get_fingerprint_type("BCFPCount useChirality=0")

    e_form, z_form = "C/C=C/C", "C/C=C\\C"
    assert list(with_chirality.from_smistring(e_form)) != list(with_chirality.from_smistring(z_form))
    assert list(without.from_smistring(e_form)) == list(without.from_smistring(z_form))


@pytest.mark.parametrize(
    "type_string",
    ["BCFP hash=md5", "BCFP radius=-1", "BCFP fpSize=0", "BCFPCount fpSize=1024", "BCFP/2"],
)
def test_bad_type_strings_are_rejected(type_string):
    with pytest.raises(ValueError):
        chemfp.get_fingerprint_type(type_string)


def test_reads_molecule_fingerprints_and_searches(mol):
    records = "CC(O)c1ccccc1 a\nCC(N)c1ccccc1 b\nCCCCCC c\n"
    reader = chemfp.read_molecule_fingerprints_from_string("BCFP", records, format="smi")
    assert reader.metadata.type == "BCFP/1 fpSize=2048 radius=2 hash=rdkit_native useChirality=1"

    arena = chemfp.load_fingerprints(reader, reorder=False)
    assert arena.ids == ["a", "b", "c"]

    query = chemfp.get_fingerprint_type("BCFP").compute_fingerprint(mol)
    hits = chemfp.simsearch(query_fp=query, targets=arena, k=3)
    ids_and_scores = hits.get_ids_and_scores()
    assert ids_and_scores[0] == ("a", 1.0)
    assert [target_id for target_id, _ in ids_and_scores][:2] == ["a", "b"]
