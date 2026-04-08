"""
Simon32/64 Block Cipher Implementation
- Block size: 32 bits (two 16-bit words)
- Key size: 64 bits (four 16-bit words)
- Max rounds: 32
Reference: NSA Simon and Speck specification (2013)
"""

import numpy as np
import struct


class SimonCipher:
    """Simon32/64 cipher with configurable number of rounds."""

    BLOCK_SIZE = 32  # bits
    KEY_SIZE = 64    # bits
    WORD_SIZE = 16   # bits
    NUM_KEY_WORDS = 4
    MAX_ROUNDS = 32
    MASK = 0xFFFF    # 16-bit mask

    # Constant sequence z for Simon32/64 (z0)
    Z = [1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0,
         1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0]

    def __init__(self, key=None):
        """
        Initialize Simon32/64 cipher.
        Args:
            key: 64-bit integer key. If None, a random key is generated.
        """
        if key is None:
            key = np.random.randint(0, 2**self.KEY_SIZE, dtype=np.uint64)
        self.key = int(key) & ((1 << self.KEY_SIZE) - 1)
        self._expand_key()

    def _left_rotate(self, val, r):
        """Left circular rotate a 16-bit value by r bits."""
        return ((val << r) | (val >> (self.WORD_SIZE - r))) & self.MASK

    def _right_rotate(self, val, r):
        """Right circular rotate a 16-bit value by r bits."""
        return ((val >> r) | (val << (self.WORD_SIZE - r))) & self.MASK

    def _expand_key(self):
        """Expand the 64-bit key into MAX_ROUNDS round keys."""
        # Split key into 4 x 16-bit words (k3, k2, k1, k0)
        k = []
        tmp = self.key
        for _ in range(self.NUM_KEY_WORDS):
            k.append(tmp & self.MASK)
            tmp >>= self.WORD_SIZE
        # k[0] = LSW ... k[3] = MSW

        self.round_keys = list(k)

        for i in range(self.NUM_KEY_WORDS, self.MAX_ROUNDS):
            tmp = self._right_rotate(self.round_keys[i - 1], 3)
            tmp ^= self.round_keys[i - 3]
            tmp ^= self._right_rotate(tmp, 1)
            new_key = (~self.round_keys[i - self.NUM_KEY_WORDS] & self.MASK) ^ tmp ^ self.Z[(i - self.NUM_KEY_WORDS) % 62] ^ 3
            self.round_keys.append(new_key & self.MASK)

    def _round_function(self, x, y, round_key):
        """
        One round of Simon32/64.
        (x, y) -> (y ^ f(x) ^ k, x)
        where f(x) = (S1(x) & S8(x)) ^ S2(x)
        """
        f_x = (self._left_rotate(x, 1) & self._left_rotate(x, 8)) ^ self._left_rotate(x, 2)
        new_x = (y ^ f_x ^ round_key) & self.MASK
        new_y = x
        return new_x, new_y

    def encrypt(self, plaintext, num_rounds=None):
        """
        Encrypt a 32-bit plaintext.
        Args:
            plaintext: 32-bit integer
            num_rounds: number of rounds to apply (default: MAX_ROUNDS)
        Returns:
            32-bit ciphertext integer
        """
        if num_rounds is None:
            num_rounds = self.MAX_ROUNDS
        num_rounds = min(num_rounds, self.MAX_ROUNDS)

        # Split plaintext into two 16-bit words
        x = (plaintext >> self.WORD_SIZE) & self.MASK  # left half
        y = plaintext & self.MASK                       # right half

        for i in range(num_rounds):
            x, y = self._round_function(x, y, self.round_keys[i])

        return ((x << self.WORD_SIZE) | y) & 0xFFFFFFFF

    def encrypt_batch(self, plaintexts, num_rounds=None):
        """
        Encrypt a batch of plaintexts.
        Args:
            plaintexts: array of 32-bit integers
            num_rounds: number of rounds to apply
        Returns:
            array of 32-bit ciphertext integers
        """
        return np.array([self.encrypt(int(p), num_rounds) for p in plaintexts], dtype=np.uint32)

    def get_block_size(self):
        return self.BLOCK_SIZE

    def get_name(self):
        return "Simon32/64"
