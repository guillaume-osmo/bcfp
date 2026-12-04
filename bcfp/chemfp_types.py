"""chemfp fingerprint types for BCFP (chemfp >= 5.2b2 type registry).

Installing bcfp registers four fingerprint families with chemfp through Python entry points
(see ``[project.entry-points]`` in pyproject.toml), so they are available wherever chemfp accepts
a fingerprint type string, including the command-line tools:

    chemfp type BCFP
    chemfp rdkit2fps --type "BCFP fpSize=1024 radius=3 hash=xxhash" mols.smi
    chemfp rdkit2fpc --type BCFP-ECFPCount mols.smi

==================  ======  ===========================================================
family              ftype   content
==================  ======  ===========================================================
``BCFP``            binary  bond-centered Morgan environments, folded to ``fpSize`` bits
``BCFP-ECFP``       binary  atom-centered (ECFP) environments, folded to ``fpSize`` bits
``BCFPCount``       count   unfolded bond-centered features with occurrence counts
``BCFP-ECFPCount``  count   unfolded atom-centered features with occurrence counts
==================  ======  ===========================================================

chemfp is an optional dependency of bcfp: this module is only imported by chemfp itself, when it
resolves one of the families above, or explicitly by the user.
"""
from chemfp import countops, rdkit_count_types, rdkit_types, text_arguments, types

import bcfp
from bcfp.fingerprints import FingerprintGenerator

HASH_FUNCTIONS = ("rdkit_native", "xxhash", "blake3")
# BCFP feature keys are 32-bit, which bounds the count fingerprints' feature space.
NUM_COUNT_FEATURES = 2**32

_SOFTWARE_PREFIX = f"bcfp/{bcfp.__version__} "


def _decode_radius(text: str) -> int:
    radius = int(text)
    if radius < 0:
        raise ValueError("must be 0 or greater")
    return radius


def _add_common_arguments(arguments: text_arguments.FingerprintArguments) -> None:
    arguments.add_int_argument(
        "radius", default=2, decoder=_decode_radius,
        help="maximum environment radius, in bonds")
    arguments.add_choice_argument(
        "hash", choices=HASH_FUNCTIONS, default="rdkit_native",
        help="hash function used to combine environment invariants")
    arguments.add_bool_argument(
        "useChirality", default=1, help="if 1, include chirality in the invariants")


def _check_common(radius, hash):  # pylint: disable=redefined-builtin
    if radius < 0:
        raise ValueError("radius must be 0 or greater")
    if hash not in HASH_FUNCTIONS:
        raise ValueError(f"hash must be one of {', '.join(HASH_FUNCTIONS)}")


def count_from_buffer(buffer: bytes):
    """Convert a BCFP ``64_32_packed`` buffer into a chemfp CountFingerprint.

    chemfp 5.2b2 moved the alternative constructors from CountFingerprint class methods
    (5.2b1: ``CountFingerprint.from_buffer_64_32_packed``) to functions in ``chemfp.countops``.
    """
    constructor = getattr(countops, "count_from_features_64_32_packed", None)
    if constructor is None:
        constructor = countops.CountFingerprint.from_buffer_64_32_packed
    return constructor(buffer)


def _make_binary_fingerprinter(fp_type):
    def make_fingerprinter(fpSize, radius, hash, useChirality):  # pylint: disable=redefined-builtin
        if fpSize <= 0:
            raise ValueError("fpSize must be positive")
        _check_common(radius, hash)
        generator = FingerprintGenerator(
            hash, fp_type, radius=radius, use_counts=False,
            use_chirality=bool(useChirality), n_bits=fpSize)
        return generator.generate_bytes

    return make_fingerprinter


def _make_count_fingerprinter(fp_type):
    def make_fingerprinter(radius, hash, useChirality):  # pylint: disable=redefined-builtin
        _check_common(radius, hash)
        generator = FingerprintGenerator(
            hash, fp_type, radius=radius, use_counts=True, use_chirality=bool(useChirality))

        def compute_fingerprint(mol):
            return count_from_buffer(generator.generate_count_buffer(mol, "64_32_packed"))

        return compute_fingerprint

    return make_fingerprinter


def _binary_arguments() -> text_arguments.FingerprintArguments:
    arguments = text_arguments.FingerprintArguments()
    arguments.add_positive_int_argument(
        "fpSize", default=2048, help="number of bits in the fingerprint")
    _add_common_arguments(arguments)
    return arguments


def _count_arguments() -> text_arguments.FingerprintArguments:
    arguments = text_arguments.FingerprintArguments()
    _add_common_arguments(arguments)
    return arguments


class _BinaryType(types.ThreadsafeFingerprinterMixin, rdkit_types.RDKitBaseFingerprintType):
    software = _SOFTWARE_PREFIX + rdkit_types.RDKitBaseFingerprintType.software
    _fingerprint_arguments = _binary_arguments()

    def __init__(self, fingerprint_kwargs=None):
        super().__init__(fingerprint_kwargs)
        self.num_bits = self.fingerprint_kwargs["fpSize"]


class _CountType(types.ThreadsafeFingerprinterMixin,
                 rdkit_count_types.RDKitBaseCountFingerprintType):
    software = _SOFTWARE_PREFIX + rdkit_count_types.RDKitBaseCountFingerprintType.software
    num_bits = NUM_COUNT_FEATURES
    _fingerprint_arguments = _count_arguments()


class BCFPFingerprintType(_BinaryType):
    """Bond-centered Morgan fingerprint (BCFP), folded to a binary fingerprint.

    Each feature is a circular environment grown from a bond instead of an atom
    (arXiv:2510.04837). Feature keys are folded with ``key % fpSize``.

    * fpSize - the number of bits in the fingerprint (default: 2048)
    * radius - maximum environment radius, in bonds (default: 2)
    * hash - rdkit_native, xxhash or blake3 (default: rdkit_native)
    * useChirality - if 1, include chirality in the invariants (default: 1)
    """
    name = "BCFP/1"
    _make_fingerprinter = staticmethod(_make_binary_fingerprinter("bcfp"))


class BCFPECFPFingerprintType(_BinaryType):
    """Atom-centered Morgan fingerprint (ECFP) as computed by BCFP, folded to binary.

    The companion of the BCFP type: same hash functions and folding, atom-centered
    environments. Concatenating both is the ECFP+BCFP representation of arXiv:2510.04837.

    * fpSize - the number of bits in the fingerprint (default: 2048)
    * radius - maximum environment radius, in bonds (default: 2)
    * hash - rdkit_native, xxhash or blake3 (default: rdkit_native)
    * useChirality - if 1, include chirality in the invariants (default: 1)
    """
    name = "BCFP-ECFP/1"
    _make_fingerprinter = staticmethod(_make_binary_fingerprinter("ecfp"))


class BCFPCountFingerprintType(_CountType):
    """Unfolded bond-centered Morgan (BCFP) count fingerprint.

    * radius - maximum environment radius, in bonds (default: 2)
    * hash - rdkit_native, xxhash or blake3 (default: rdkit_native)
    * useChirality - if 1, include chirality in the invariants (default: 1)
    """
    name = "BCFPCount/1"
    _make_fingerprinter = staticmethod(_make_count_fingerprinter("bcfp"))


class BCFPECFPCountFingerprintType(_CountType):
    """Unfolded atom-centered Morgan (ECFP) count fingerprint as computed by BCFP.

    * radius - maximum environment radius, in bonds (default: 2)
    * hash - rdkit_native, xxhash or blake3 (default: rdkit_native)
    * useChirality - if 1, include chirality in the invariants (default: 1)
    """
    name = "BCFP-ECFPCount/1"
    _make_fingerprinter = staticmethod(_make_count_fingerprinter("ecfp"))


# One entry point per family: chemfp requires the types a resolver adds to belong to the family
# named by the entry point.
def register_bcfp(registry):
    registry.add_type(BCFPFingerprintType())


def register_bcfp_ecfp(registry):
    registry.add_type(BCFPECFPFingerprintType())


def register_bcfp_count(registry):
    registry.add_type(BCFPCountFingerprintType())


def register_bcfp_ecfp_count(registry):
    registry.add_type(BCFPECFPCountFingerprintType())


def register_chemfp_types(registry):
    """Register every BCFP type at once; the hook used by ``chemfp -m bcfp.chemfp_types``."""
    register_bcfp(registry)
    register_bcfp_ecfp(registry)
    register_bcfp_count(registry)
    register_bcfp_ecfp_count(registry)
