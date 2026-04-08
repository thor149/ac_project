"""
Grain-128 Stream Cipher Implementation.
- Key size: 128 bits
- IV / block size: 64 bits  (lower 64 bits used as IV; rest padded with 1s)
- Output: first 64 keystream bits after initialization
- MAX_ROUNDS: 256 (standard full init); vary r for ML learnability study

For the ML study the cipher is treated as a keyed function:
    IV (64 bits)  -->  keystream[:64] (64 bits)
with a fixed secret key and r initialization rounds.
At r=0 the state is trivially structured; at r=256 it is pseudo-random.

Reference: Hell, Johansson, Meier, Maximov, "Grain-128: A Stream Cipher for
128-Bit Security", eSTREAM, 2006.
"""

import numpy as np


class Grain128Cipher:
    """
    Grain-128 stream cipher with configurable initialization rounds.

    Input  = 64-bit IV  (used as ML 'plaintext')
    Output = first 64 keystream bits  (used as ML 'ciphertext')
    Block size = 64  (compatible with dataset.py / int_to_bits_batch)
    """

    BLOCK_SIZE = 64   # IV width == keystream output width
    KEY_SIZE   = 128
    MAX_ROUNDS = 256  # Standard full initialization

    def __init__(self, key=None):
        """
        Initialize Grain-128.
        Args:
            key: 128-bit integer. If None, a random key is generated.
        """
        if key is None:
            lo = int(np.random.randint(0, 2**32, dtype=np.uint32)) | \
                 (int(np.random.randint(0, 2**32, dtype=np.uint32)) << 32)
            hi = int(np.random.randint(0, 2**32, dtype=np.uint32)) | \
                 (int(np.random.randint(0, 2**32, dtype=np.uint32)) << 32)
            key = lo | (hi << 64)
        self.key = key & ((1 << self.KEY_SIZE) - 1)
        # Pre-expand key into 128 bits (index 0 = LSB)
        self._key_bits = [(self.key >> i) & 1 for i in range(self.KEY_SIZE)]

    # ------------------------------------------------------------------
    # Register feedback / output functions  (Grain-128 specification)
    # ------------------------------------------------------------------

    @staticmethod
    def _lfsr_feedback(s):
        """LFSR: f(x) = 1 + x^7 + x^38 + x^70 + x^81 + x^96 + x^128"""
        return s[0] ^ s[7] ^ s[38] ^ s[70] ^ s[81] ^ s[96]

    @staticmethod
    def _nfsr_feedback(s, b):
        """NFSR feedback g; s[0] feeds into NFSR for coupling."""
        return (s[0] ^ b[0] ^ b[26] ^ b[56] ^ b[91] ^ b[96] ^
                (b[3]  & b[67]) ^
                (b[11] & b[13]) ^
                (b[17] & b[18]) ^
                (b[27] & b[59]) ^
                (b[40] & b[48]) ^
                (b[61] & b[65]) ^
                (b[68] & b[84]))

    @staticmethod
    def _h(s, b):
        """
        Output function h.
        h(x) = x0*x1 ^ x2*x3 ^ x4*x5 ^ x6*x7 ^ x0*x4*x8
        taps: (s[2], b[12], s[15], b[95], s[36], s[45], s[64], s[73], s[89])
        Output bit: y = h() ^ b[93] ^ s[93]
        """
        x0, x1 = s[2],  b[12]
        x2, x3 = s[15], b[95]
        x4, x5 = s[36], s[45]
        x6, x7 = s[64], s[73]
        x8      = s[89]
        h = (x0*x1) ^ (x2*x3) ^ (x4*x5) ^ (x6*x7) ^ (x0*x4*x8)
        return h ^ b[93] ^ s[93]

    # ------------------------------------------------------------------
    # Core cipher operation
    # ------------------------------------------------------------------

    def _run(self, iv_int, num_init_rounds):
        """
        Load IV + key, run num_init_rounds init rounds, then produce
        BLOCK_SIZE keystream bits.
        """
        # LFSR: s[0..63] = IV bits (LSB first), s[64..127] = 1
        s = [(iv_int >> i) & 1 for i in range(64)] + [1] * 64
        # NFSR: b[0..127] = key bits
        b = list(self._key_bits)

        # Initialization (output fed back into both registers)
        for _ in range(num_init_rounds):
            y  = self._h(s, b)
            lf = self._lfsr_feedback(s) ^ y
            nf = self._nfsr_feedback(s, b) ^ y
            s  = s[1:] + [lf & 1]
            b  = b[1:] + [nf & 1]

        # Keystream generation (no feedback)
        ks = 0
        for i in range(self.BLOCK_SIZE):
            y  = self._h(s, b)
            ks |= y << i
            lf = self._lfsr_feedback(s)
            nf = self._nfsr_feedback(s, b)
            s  = s[1:] + [lf & 1]
            b  = b[1:] + [nf & 1]

        return ks

    # ------------------------------------------------------------------
    # Public interface (matches Simon / PRESENT API)
    # ------------------------------------------------------------------

    def encrypt(self, plaintext, num_rounds=None):
        """
        'Encrypt' an IV by returning the first BLOCK_SIZE keystream bits
        produced after num_rounds initialization rounds.

        Args:
            plaintext: 64-bit IV integer
            num_rounds: number of initialization rounds (0..256)
        Returns:
            64-bit keystream integer
        """
        if num_rounds is None:
            num_rounds = self.MAX_ROUNDS
        num_rounds = min(num_rounds, self.MAX_ROUNDS)
        iv = int(plaintext) & ((1 << self.BLOCK_SIZE) - 1)
        return self._run(iv, num_rounds)

    def encrypt_batch(self, plaintexts, num_rounds=None):
        """Encrypt a batch of IVs; returns uint64 array."""
        return np.array(
            [self.encrypt(int(p), num_rounds) for p in plaintexts],
            dtype=np.uint64
        )

    def get_block_size(self):
        return self.BLOCK_SIZE

    def get_name(self):
        return "Grain-128"
