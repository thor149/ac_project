"""
Main experiment runner for cipher learnability study.
Runs Phase I (single-round learning) and Phase II (progressive rounds).

Cipher configs:
 - Simon32/64 (32-bit block): primary cipher, large dataset, fast
 - PRESENT-80 (64-bit block): secondary cipher, smaller dataset
 - Grain128 (stream cipher): optional, smallest dataset due to 128-bit I/O
"""

import os
import json
import time
import numpy as np
import torch

from dataset import generate_dataset, create_train_test_split
from models import get_model
from models.mine import MINEEstimator
from train import train_model
from evaluate import bitwise_accuracy, hamming_distance


# ============================================================
# Configuration — Per-cipher settings for practical runtimes
# ============================================================
CIPHER_CONFIGS = {
    'simon': {
        'num_train_samples': 50_000,
        'num_test_samples': 10_000,
        'max_rounds': 8,
        'epochs': 40,
        'batch_size': 512,
        'lr': 1e-3,
        'patience': 8,
        'mine_iterations': 1500,
        'mine_samples': 10_000,
    },
    'present': {
        'num_train_samples': 15_000,
        'num_test_samples': 3_000,
        'max_rounds': 6,
        'epochs': 30,
        'batch_size': 256,
        'lr': 1e-3,
        'patience': 8,
        'mine_iterations': 1000,
        'mine_samples': 5_000,
    },
    # Grain-128: stream cipher — vary initialization rounds (0=no init, 256=full)
    # 64-bit block (IV->keystream). Interesting learnability range: r=1..8.
    'grain128': {
        'num_train_samples': 20_000,
        'num_test_samples': 5_000,
        'max_rounds': 8,
        'epochs': 40,
        'batch_size': 256,
        'lr': 1e-3,
        'patience': 8,
        'mine_iterations': 1000,
        'mine_samples': 5_000,
    },
}

GLOBAL_CONFIG = {
    'ciphers': ['simon', 'present', 'grain128'],
    'models': ['logistic', 'mlp', 'cnn'],
    'seed': 42,
    'results_dir': 'results',
}


def run_single_experiment(cipher_name, model_name, num_rounds, cipher_cfg, device='cpu', verbose=True):
    """
    Run a single experiment: one cipher, one model, one round count.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Cipher: {cipher_name.upper()} | Model: {model_name.upper()} | Rounds: {num_rounds}")
        print(f"{'='*60}")

    total_samples = cipher_cfg['num_train_samples'] + cipher_cfg['num_test_samples']

    t0 = time.time()
    data = generate_dataset(
        cipher_name,
        num_rounds=num_rounds,
        num_samples=total_samples,
        seed=GLOBAL_CONFIG['seed'] + num_rounds,
    )
    t_data = time.time() - t0
    if verbose:
        print(f"  Dataset generated in {t_data:.1f}s ({total_samples} samples)")

    train_data, test_data = create_train_test_split(
        data, test_ratio=cipher_cfg['num_test_samples'] / total_samples
    )

    block_size = data['block_size']

    # Create model
    model = get_model(model_name, input_size=block_size, output_size=block_size)

    if verbose:
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {num_params:,}")

    train_config = {
        'epochs': cipher_cfg['epochs'],
        'batch_size': cipher_cfg['batch_size'],
        'lr': cipher_cfg['lr'],
        'patience': cipher_cfg['patience'],
    }

    results = train_model(model, train_data, test_data,
                          config=train_config, device=device, verbose=verbose)

    results.update({
        'cipher': cipher_name,
        'model': model_name,
        'num_rounds': num_rounds,
        'block_size': block_size,
    })

    if verbose:
        print(f"\n  Final Bitwise Accuracy: {results['final_bitwise_accuracy']:.4f}")
        print(f"  Final Hamming Distance: {results['final_hamming_distance']:.2f}")
        print(f"  Training Time: {results['training_time']:.1f}s")

    return results


def run_mine_experiment(cipher_name, max_rounds, cipher_cfg, device='cpu', verbose=True):
    """
    Run MINE to estimate mutual information across different round counts.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"MINE Analysis: {cipher_name.upper()}")
        print(f"{'='*60}")

    mi_results = {}

    for r in range(1, max_rounds + 1):
        if verbose:
            print(f"\n  Estimating MI for {r} rounds...")

        data = generate_dataset(
            cipher_name,
            num_rounds=r,
            num_samples=cipher_cfg['mine_samples'],
            seed=GLOBAL_CONFIG['seed'] + r,
        )

        block_size = data['block_size']

        mine = MINEEstimator(block_size, block_size, hidden_size=256, lr=1e-3, device=device)
        mi = mine.estimate(data['P_bits'], data['C_bits'],
                           num_iterations=cipher_cfg['mine_iterations'],
                           batch_size=256)

        mi_results[r] = float(mi)

        if verbose:
            print(f"    MI estimate (r={r}): {mi:.4f} nats")

    return mi_results


def run_full_experiment(device='cpu'):
    """
    Run the complete experiment pipeline.
    Phase I: Single-round learning for all models and ciphers.
    Phase II: Progressive rounds for all models and ciphers.
    Also runs MINE analysis.
    """
    os.makedirs(GLOBAL_CONFIG['results_dir'], exist_ok=True)

    all_results = []
    mine_results = {}

    start_time = time.time()

    for cipher_name in GLOBAL_CONFIG['ciphers']:
        cipher_cfg = CIPHER_CONFIGS[cipher_name]
        max_rounds = cipher_cfg['max_rounds']

        print(f"\n{'#'*60}")
        print(f"# CIPHER: {cipher_name.upper()} (block_size depends on cipher)")
        print(f"# Rounds: 1..{max_rounds}, Samples: {cipher_cfg['num_train_samples']}+{cipher_cfg['num_test_samples']}")
        print(f"{'#'*60}")

        # Phase I & II: Train models across rounds
        for model_name in GLOBAL_CONFIG['models']:
            for num_rounds in range(1, max_rounds + 1):
                try:
                    result = run_single_experiment(
                        cipher_name, model_name, num_rounds,
                        cipher_cfg, device=device, verbose=True
                    )
                    all_results.append(result)

                    # Save intermediate results
                    save_results(all_results, mine_results, GLOBAL_CONFIG['results_dir'])

                except Exception as e:
                    print(f"ERROR: {cipher_name}/{model_name}/r={num_rounds}: {e}")
                    import traceback
                    traceback.print_exc()

        # MINE analysis
        try:
            mi = run_mine_experiment(cipher_name, max_rounds, cipher_cfg, device=device)
            mine_results[cipher_name] = mi
            save_results(all_results, mine_results, GLOBAL_CONFIG['results_dir'])
        except Exception as e:
            print(f"ERROR in MINE for {cipher_name}: {e}")
            import traceback
            traceback.print_exc()

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Total experiment time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'='*60}")

    save_results(all_results, mine_results, GLOBAL_CONFIG['results_dir'])

    return all_results, mine_results


def save_results(all_results, mine_results, results_dir):
    """Save experiment results to JSON files."""
    # Save main results (without per-epoch history for compact size)
    compact_results = []
    for r in all_results:
        compact = {k: v for k, v in r.items() if k != 'history'}
        compact_results.append(compact)

    with open(os.path.join(results_dir, 'results.json'), 'w') as f:
        json.dump(compact_results, f, indent=2, default=str)

    # Save full results with history
    serializable_results = []
    for r in all_results:
        sr = {}
        for k, v in r.items():
            if k == 'history':
                sr[k] = {hk: [float(x) for x in hv] for hk, hv in v.items()}
            elif isinstance(v, (np.floating, np.integer)):
                sr[k] = float(v)
            else:
                sr[k] = v
        serializable_results.append(sr)

    with open(os.path.join(results_dir, 'results_full.json'), 'w') as f:
        json.dump(serializable_results, f, indent=2)

    # Save MINE results
    if mine_results:
        mine_json = {}
        for cipher, mi_dict in mine_results.items():
            mine_json[cipher] = {str(k): v for k, v in mi_dict.items()}

        with open(os.path.join(results_dir, 'mine_results.json'), 'w') as f:
            json.dump(mine_json, f, indent=2)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    all_results, mine_results = run_full_experiment(device=device)

    print("\nExperiment complete! Run 'python plot_results.py' to generate plots.")
