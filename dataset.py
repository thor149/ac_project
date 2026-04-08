"""
Dataset generation for cipher learnability experiments.
Generates plaintext-ciphertext pairs as binary vectors for ML training.
"""

import numpy as np
from ciphers import get_cipher


def int_to_bits(val, num_bits):
    """Convert an integer to a binary vector (MSB first)."""
    return np.array([(val >> (num_bits - 1 - i)) & 1 for i in range(num_bits)], dtype=np.float32)


def bits_to_int(bits):
    """Convert a binary vector (MSB first) to an integer."""
    val = 0
    for b in bits:
        val = (val << 1) | int(b > 0.5)
    return val


def int_to_bits_batch(vals, num_bits):
    """
    Convert a batch of integers to binary vectors.
    Args:
        vals: array of integers
        num_bits: number of bits per value
    Returns:
        (N, num_bits) array of binary vectors
    """
    N = len(vals)
    bits = np.zeros((N, num_bits), dtype=np.float32)
    for b in range(num_bits):
        # Use Python int to avoid numpy overflow with large shifts
        shift = num_bits - 1 - b
        if num_bits > 32:
            # Handle 64-bit values element-wise to avoid overflow
            for i in range(N):
                bits[i, b] = (int(vals[i]) >> shift) & 1
        else:
            bits[:, b] = (vals.astype(np.int64) >> shift) & 1
    return bits


def bits_to_int_batch(bits):
    """
    Convert a batch of binary vectors to integers.
    Args:
        bits: (N, num_bits) array of binary vectors
    Returns:
        array of integers
    """
    num_bits = bits.shape[1]
    if num_bits > 32:
        # Handle 64-bit values element-wise
        result = np.zeros(bits.shape[0], dtype=np.uint64)
        for i in range(bits.shape[0]):
            val = 0
            for b in range(num_bits):
                if bits[i, b] > 0.5:
                    val |= (1 << (num_bits - 1 - b))
            result[i] = val
        return result
    else:
        powers = np.array([1 << (num_bits - 1 - i) for i in range(num_bits)], dtype=np.int64)
        return (bits > 0.5).astype(np.int64) @ powers


def generate_dataset(cipher_name, num_rounds, num_samples, key=None, seed=None):
    """
    Generate a dataset of plaintext-ciphertext pairs.
    
    Args:
        cipher_name: Name of the cipher ('simon' or 'present')
        num_rounds: Number of cipher rounds to apply
        num_samples: Number of plaintext-ciphertext pairs
        key: Fixed key (None for random)
        seed: Random seed for reproducibility
        
    Returns:
        dict with keys:
            'P_bits': (N, block_size) plaintext bit vectors
            'C_bits': (N, block_size) ciphertext bit vectors
            'P_int': (N,) plaintext integers
            'C_int': (N,) ciphertext integers
            'cipher_name': str
            'num_rounds': int
            'block_size': int
    """
    if seed is not None:
        np.random.seed(seed)
    
    cipher = get_cipher(cipher_name, key=key)
    block_size = cipher.get_block_size()
    
    # Generate random plaintexts
    if block_size <= 32:
        plaintexts = np.random.randint(0, 2**block_size, size=num_samples, dtype=np.uint32)
    elif block_size <= 64:
        # For 64-bit blocks, generate as two 32-bit halves to avoid overflow
        high = np.random.randint(0, 2**32, size=num_samples, dtype=np.uint64)
        low = np.random.randint(0, 2**32, size=num_samples, dtype=np.uint64)
        plaintexts = (high << 32) | low
    else:
        # For block sizes > 64 bits, generate random plaintexts as Python ints
        chunks = (block_size + 31) // 32
        plaintexts = np.array([
            sum(int(np.random.randint(0, 2**32, dtype=np.uint32)) << (32 * i)
                for i in range(chunks))
            for _ in range(num_samples)
        ], dtype=object)
    
    # Encrypt
    ciphertexts = cipher.encrypt_batch(plaintexts, num_rounds=num_rounds)
    
    # Convert to bit vectors
    P_bits = int_to_bits_batch(plaintexts, block_size)
    C_bits = int_to_bits_batch(ciphertexts, block_size)
    
    return {
        'P_bits': P_bits,
        'C_bits': C_bits,
        'P_int': plaintexts,
        'C_int': ciphertexts,
        'cipher_name': cipher_name,
        'num_rounds': num_rounds,
        'block_size': block_size,
    }


def create_train_test_split(data, test_ratio=0.2):
    """
    Split a dataset into train and test sets.
    
    Args:
        data: dict from generate_dataset
        test_ratio: fraction of data to use for testing
        
    Returns:
        (train_data, test_data) dicts
    """
    N = len(data['P_bits'])
    indices = np.random.permutation(N)
    split = int(N * (1 - test_ratio))
    
    train_idx = indices[:split]
    test_idx = indices[split:]
    
    train_data = {
        'P_bits': data['P_bits'][train_idx],
        'C_bits': data['C_bits'][train_idx],
        'P_int': data['P_int'][train_idx],
        'C_int': data['C_int'][train_idx],
        'cipher_name': data['cipher_name'],
        'num_rounds': data['num_rounds'],
        'block_size': data['block_size'],
    }
    
    test_data = {
        'P_bits': data['P_bits'][test_idx],
        'C_bits': data['C_bits'][test_idx],
        'P_int': data['P_int'][test_idx],
        'C_int': data['C_int'][test_idx],
        'cipher_name': data['cipher_name'],
        'num_rounds': data['num_rounds'],
        'block_size': data['block_size'],
    }
    
    return train_data, test_data


if __name__ == '__main__':
    # Quick test
    for cipher_name in ['simon', 'present']:
        data = generate_dataset(cipher_name, num_rounds=1, num_samples=100, seed=42)
        print(f"\n{cipher_name.upper()} (block_size={data['block_size']}):")
        print(f"  Plaintext bits shape: {data['P_bits'].shape}")
        print(f"  Ciphertext bits shape: {data['C_bits'].shape}")
        print(f"  Sample plaintext:  {data['P_int'][0]} -> bits: {data['P_bits'][0][:8]}...")
        print(f"  Sample ciphertext: {data['C_int'][0]} -> bits: {data['C_bits'][0][:8]}...")
        
        # Verify round-trip
        recovered = bits_to_int_batch(int_to_bits_batch(data['P_int'][:5], data['block_size']))
        assert np.all(recovered == data['P_int'][:5]), "Bit conversion round-trip failed!"
        print(f"  Bit conversion round-trip: OK")
