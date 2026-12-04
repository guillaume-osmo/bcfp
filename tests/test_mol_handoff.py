"""A molecule passed as an RDKit Mol must give the same fingerprint as its pickle.

The binding may read a Mol in place instead of copying it.  The pickle input always takes the
copy path, so comparing the two covers the in-place path, and the Mol must come back unchanged.
"""
import itertools

import pytest
from rdkit import Chem

from bcfp import FingerprintGenerator

SMILES = [
    "CCO",  # no rings, no stereo
    "c1ccccc1CC2CCNC2",  # rings, no stereo marks
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "C/C=C/C",
    "C/C=C\\C",
    "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O",
    "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O",
    "F[C@](Cl)(Br)I",
    "C1CC2CCC1C2",  # bridged
]
SETTINGS = list(itertools.product(("bcfp", "ecfp"), ("rdkit_native", "xxhash", "blake3"), (False, True)))


@pytest.mark.parametrize("fp_type,hash_func,use_chirality", SETTINGS)
def test_mol_input_equals_pickle_input(fp_type, hash_func, use_chirality):
    generator = FingerprintGenerator(hash_func, fp_type, radius=2, use_counts=True, use_chirality=use_chirality)
    for smiles in SMILES:
        mol = Chem.MolFromSmiles(smiles)
        pickled = mol.ToBinary()
        assert generator.generate_count_buffer(mol) == generator.generate_count_buffer(pickled), smiles
        assert generator.generate_bytes(mol) == generator.generate_bytes(pickled), smiles


@pytest.mark.parametrize("fp_type,hash_func,use_chirality", SETTINGS)
def test_caller_molecule_is_not_modified(fp_type, hash_func, use_chirality):
    generator = FingerprintGenerator(hash_func, fp_type, radius=2, use_counts=True, use_chirality=use_chirality)
    for smiles in SMILES:
        mol = Chem.MolFromSmiles(smiles)
        before = (Chem.MolToSmiles(mol), mol.ToBinary())
        for _ in range(3):
            generator.generate_count_buffer(mol)
        assert (Chem.MolToSmiles(mol), mol.ToBinary()) == before, smiles


def test_repeated_calls_are_stable():
    generator = FingerprintGenerator("rdkit_native", "bcfp", radius=2, use_counts=True, use_chirality=True)
    mol = Chem.MolFromSmiles("CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O")
    first = generator.generate_count_buffer(mol)
    assert all(generator.generate_count_buffer(mol) == first for _ in range(5))
