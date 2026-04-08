"""
PRESENT-80 Lightweight Block Cipher Implementation
- Block size: 64 bits
- Key size: 80 bits
- Max rounds: 31
Reference: Bogdanov et al., "PRESENT: An Ultra-Lightweight Block Cipher" (CHES 2007)
"""

import numpy as np


class PresentCipher:
    """PRESENT-80 cipher with configurable number of rounds."""

    BLOCK_SIZE = 64  # bits
    KEY_SIZE = 80    # bits
    MAX_ROUNDS = 31

    # PRESENT S-box (4-bit)
    SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
            0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]

    # Bit permutation table (64-bit)
    PBOX = [
        0, 16, 32, 48, 1, 17, 33, 49,
        2, 18, 34, 50, 3, 19, 35, 51,
        4, 20, 36, 52, 5, 21, 37, 53,
        6, 22, 38, 54, 7, 23, 39, 55,
        8, 24, 40, 56, 9, 25, 41, 57,
        10, 26, 42, 58, 11, 27, 43, 59,
        12, 28, 44, 60, 13, 29, 45, 61,
        14, 30, 46, 62, 15, 31, 47, 63
    ]

    def __init__(self, key=None):
        """
        Initialize PRESENT-80 cipher.
        Args:
            key: 80-bit integer key. If None, a random key is generated.
        """
        if key is None:
            key = int(np.random.randint(0, 2**64, dtype=np.uint64)) | (np.random.randint(0, 2**16) << 64)
        self.key = key & ((1 << self.KEY_SIZE) - 1)
        self._generate_round_keys()

    def _generate_round_keys(self):
        """Generate round keys for all rounds using the key schedule."""
        self.round_keys = []
        key_register = self.key

        for i in range(self.MAX_ROUNDS + 1):
            # Extract the 64 most significant bits as round key
            round_key = key_register >> 16
            self.round_keys.append(round_key & ((1 << 64) - 1))

            # Key schedule update:
            # 1. Rotate left by 61
            key_register = ((key_register << 61) | (key_register >> 19)) & ((1 << 80) - 1)

            # 2. S-box the 4 most significant bits
            top_nibble = (key_register >> 76) & 0xF
            key_register = (key_register & ((1 << 76) - 1)) | (self.SBOX[top_nibble] << 76)

            # 3. XOR bits [19:15] with round counter
            round_counter = (i + 1) & 0x1F
            key_register ^= (round_counter << 15)

    def _sbox_layer(self, state):
        """Apply the S-box to each 4-bit nibble of the 64-bit state."""
        output = 0
        for i in range(16):
            nibble = (state >> (i * 4)) & 0xF
            output |= self.SBOX[nibble] << (i * 4)
        return output

    def _pbox_layer(self, state):
        """Apply the bit permutation to the 64-bit state."""
        output = 0
        for i in range(64):
            if state & (1 << i):
                output |= 1 << self.PBOX[i]
        return output

    def encrypt(self, plaintext, num_rounds=None):
        """
        Encrypt a 64-bit plaintext.
        Args:
            plaintext: 64-bit integer
            num_rounds: number of rounds to apply (default: MAX_ROUNDS)
        Returns:
            64-bit ciphertext integer
        """
        if num_rounds is None:
            num_rounds = self.MAX_ROUNDS
        num_rounds = min(num_rounds, self.MAX_ROUNDS)

        state = int(plaintext) & ((1 << 64) - 1)

        for i in range(num_rounds):
            # AddRoundKey
            state ^= self.round_keys[i]
            # S-box layer
            state = self._sbox_layer(state)
            # P-box layer
            state = self._pbox_layer(state)

        # Final AddRoundKey
        state ^= self.round_keys[num_rounds]

        return state

    def encrypt_batch(self, plaintexts, num_rounds=None):
        """
        Encrypt a batch of plaintexts.
        Args:
            plaintexts: array of 64-bit integers
            num_rounds: number of rounds to apply
        Returns:
            array of 64-bit ciphertext integers
        """
        return np.array([self.encrypt(int(p), num_rounds) for p in plaintexts], dtype=np.uint64)

    def get_block_size(self):
        return self.BLOCK_SIZE

    def get_name(self):
        return "PRESENT-80"
