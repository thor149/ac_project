"""
Lightweight cipher implementations for the ML learnability study.
Supports Simon32/64 (block), PRESENT-80 (block), and Grain128 (stream).
"""

from .simon import SimonCipher
from .present_cipher import PresentCipher
from .grain128 import Grain128Cipher

CIPHER_REGISTRY = {
    'simon': SimonCipher,
    'present': PresentCipher,
    'grain128': Grain128Cipher,
}

def get_cipher(name, key=None):
    """Factory function to get a cipher instance by name."""
    name = name.lower()
    if name not in CIPHER_REGISTRY:
        raise ValueError(f"Unknown cipher: {name}. Available: {list(CIPHER_REGISTRY.keys())}")
    return CIPHER_REGISTRY[name](key=key)
