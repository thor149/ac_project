"""
Plotting and visualization for cipher learnability experiments.
Generates publication-quality plots for accuracy vs rounds, model comparisons,
training curves, and MINE analysis.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.labelsize'] = 14
matplotlib.rcParams['axes.titlesize'] = 15
matplotlib.rcParams['legend.fontsize'] = 11
matplotlib.rcParams['figure.dpi'] = 150


# Color palette for models
MODEL_COLORS = {
    'logistic': '#E74C3C',   # Red
    'mlp': '#3498DB',        # Blue
    'cnn': '#2ECC71',        # Green
}

MODEL_MARKERS = {
    'logistic': 'o',
    'mlp': 's',
    'cnn': '^',
}

MODEL_LABELS = {
    'logistic': 'Logistic Regression',
    'mlp': 'Multi-Layer Perceptron',
    'cnn': 'Convolutional NN',
}

CIPHER_STYLES = {
    'simon': '-',
    'present': '--',
    'grain128': ':',
}


def load_results(results_dir='results'):
    """Load experiment results from JSON files."""
    with open(os.path.join(results_dir, 'results.json'), 'r') as f:
        results = json.load(f)
    
    mine_results = {}
    mine_path = os.path.join(results_dir, 'mine_results.json')
    if os.path.exists(mine_path):
        with open(mine_path, 'r') as f:
            mine_results = json.load(f)
    
    full_results = []
    full_path = os.path.join(results_dir, 'results_full.json')
    if os.path.exists(full_path):
        with open(full_path, 'r') as f:
            full_results = json.load(f)
    
    return results, mine_results, full_results


def plot_accuracy_vs_rounds(results, results_dir='results'):
    """
    Plot bitwise accuracy vs number of rounds for each cipher and model.
    This is the primary figure showing how learnability degrades.
    """
    ciphers = sorted(set(r['cipher'] for r in results))
    
    fig, axes = plt.subplots(1, len(ciphers), figsize=(7 * len(ciphers), 5.5), squeeze=False)
    
    for idx, cipher in enumerate(ciphers):
        ax = axes[0, idx]
        cipher_results = [r for r in results if r['cipher'] == cipher]
        models = sorted(set(r['model'] for r in cipher_results))
        
        for model_name in models:
            model_results = [r for r in cipher_results if r['model'] == model_name]
            model_results.sort(key=lambda x: x['num_rounds'])
            
            rounds = [r['num_rounds'] for r in model_results]
            accs = [r['final_bitwise_accuracy'] for r in model_results]
            
            ax.plot(rounds, accs, 
                    color=MODEL_COLORS.get(model_name, 'gray'),
                    marker=MODEL_MARKERS.get(model_name, 'o'),
                    linestyle='-', linewidth=2, markersize=7,
                    label=MODEL_LABELS.get(model_name, model_name))
        
        # Random guessing baseline
        ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='Random Guess (0.5)')
        
        ax.set_xlabel('Number of Rounds ($r$)')
        ax.set_ylabel('Bitwise Accuracy')
        ax.set_title(f'{cipher.upper()} Cipher')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.45, 1.02])
        ax.set_xticks(range(1, max(r['num_rounds'] for r in cipher_results) + 1))
    
    plt.suptitle('Bitwise Accuracy vs Number of Cipher Rounds', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'accuracy_vs_rounds.png'), 
                bbox_inches='tight', dpi=200)
    plt.close()
    print("Saved: accuracy_vs_rounds.png")


def plot_hamming_vs_rounds(results, results_dir='results'):
    """Plot average Hamming distance vs number of rounds."""
    ciphers = sorted(set(r['cipher'] for r in results))
    
    fig, axes = plt.subplots(1, len(ciphers), figsize=(7 * len(ciphers), 5.5), squeeze=False)
    
    for idx, cipher in enumerate(ciphers):
        ax = axes[0, idx]
        cipher_results = [r for r in results if r['cipher'] == cipher]
        models = sorted(set(r['model'] for r in cipher_results))
        block_size = cipher_results[0]['block_size']
        
        for model_name in models:
            model_results = [r for r in cipher_results if r['model'] == model_name]
            model_results.sort(key=lambda x: x['num_rounds'])
            
            rounds = [r['num_rounds'] for r in model_results]
            hams = [r['final_hamming_distance'] for r in model_results]
            
            ax.plot(rounds, hams,
                    color=MODEL_COLORS.get(model_name, 'gray'),
                    marker=MODEL_MARKERS.get(model_name, 'o'),
                    linestyle='-', linewidth=2, markersize=7,
                    label=MODEL_LABELS.get(model_name, model_name))
        
        # Random guessing Hamming distance = block_size / 2
        ax.axhline(y=block_size / 2, color='gray', linestyle=':', linewidth=1.5, alpha=0.7,
                    label=f'Random Guess ({block_size/2:.0f})')
        
        ax.set_xlabel('Number of Rounds ($r$)')
        ax.set_ylabel('Average Hamming Distance')
        ax.set_title(f'{cipher.upper()} Cipher (block size = {block_size})')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(1, max(r['num_rounds'] for r in cipher_results) + 1))
    
    plt.suptitle('Hamming Distance vs Number of Cipher Rounds', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'hamming_vs_rounds.png'),
                bbox_inches='tight', dpi=200)
    plt.close()
    print("Saved: hamming_vs_rounds.png")


def plot_model_comparison_bars(results, results_dir='results'):
    """Bar chart comparing models at specific round counts."""
    ciphers = sorted(set(r['cipher'] for r in results))
    
    for cipher in ciphers:
        cipher_results = [r for r in results if r['cipher'] == cipher]
        models = sorted(set(r['model'] for r in cipher_results))
        max_round = max(r['num_rounds'] for r in cipher_results)
        
        # Select a few representative round counts
        if max_round <= 5:
            selected_rounds = list(range(1, max_round + 1))
        else:
            selected_rounds = [1, 2, 3, max_round // 2, max_round]
            selected_rounds = sorted(set(r for r in selected_rounds if r <= max_round))
        
        fig, ax = plt.subplots(figsize=(10, 5.5))
        
        x = np.arange(len(selected_rounds))
        width = 0.8 / len(models)
        
        for i, model_name in enumerate(models):
            accs = []
            for r_count in selected_rounds:
                match = [r for r in cipher_results 
                         if r['model'] == model_name and r['num_rounds'] == r_count]
                accs.append(match[0]['final_bitwise_accuracy'] if match else 0)
            
            ax.bar(x + i * width - (len(models) - 1) * width / 2, accs,
                   width=width, color=MODEL_COLORS.get(model_name, 'gray'),
                   label=MODEL_LABELS.get(model_name, model_name),
                   edgecolor='white', linewidth=0.5)
        
        ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.7)
        ax.set_xlabel('Number of Rounds')
        ax.set_ylabel('Bitwise Accuracy')
        ax.set_title(f'Model Comparison — {cipher.upper()} Cipher')
        ax.set_xticks(x)
        ax.set_xticklabels([f'r={r}' for r in selected_rounds])
        ax.legend(loc='upper right', framealpha=0.9)
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'model_comparison_{cipher}.png'),
                    bbox_inches='tight', dpi=200)
        plt.close()
        print(f"Saved: model_comparison_{cipher}.png")


def plot_training_curves(full_results, results_dir='results'):
    """Plot training loss and accuracy curves for selected experiments."""
    if not full_results:
        print("No full results with training history available.")
        return
    
    ciphers = sorted(set(r['cipher'] for r in full_results if 'history' in r))
    
    for cipher in ciphers:
        cipher_results = [r for r in full_results 
                          if r['cipher'] == cipher and 'history' in r]
        models = sorted(set(r['model'] for r in cipher_results))
        
        # Plot training curves for r=1 (should learn well)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        for model_name in models:
            r1_results = [r for r in cipher_results 
                          if r['model'] == model_name and r['num_rounds'] == 1]
            if not r1_results:
                continue
            
            history = r1_results[0]['history']
            epochs = range(1, len(history['train_loss']) + 1)
            
            color = MODEL_COLORS.get(model_name, 'gray')
            label = MODEL_LABELS.get(model_name, model_name)
            
            axes[0].plot(epochs, history['train_loss'], color=color, linestyle='-', 
                         linewidth=1.5, alpha=0.7, label=f'{label} (train)')
            axes[0].plot(epochs, history['test_loss'], color=color, linestyle='--', 
                         linewidth=1.5, label=f'{label} (test)')
            
            axes[1].plot(epochs, history['train_bitwise_acc'], color=color, linestyle='-', 
                         linewidth=1.5, alpha=0.7, label=f'{label} (train)')
            axes[1].plot(epochs, history['test_bitwise_acc'], color=color, linestyle='--', 
                         linewidth=1.5, label=f'{label} (test)')
        
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('BCE Loss')
        axes[0].set_title(f'Training Loss — {cipher.upper()} (r=1)')
        axes[0].legend(loc='best', fontsize=9, framealpha=0.9)
        axes[0].grid(True, alpha=0.3)
        
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Bitwise Accuracy')
        axes[1].set_title(f'Bitwise Accuracy — {cipher.upper()} (r=1)')
        axes[1].legend(loc='best', fontsize=9, framealpha=0.9)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'training_curves_{cipher}_r1.png'),
                    bbox_inches='tight', dpi=200)
        plt.close()
        print(f"Saved: training_curves_{cipher}_r1.png")


def plot_mine_results(mine_results, results_dir='results'):
    """Plot mutual information estimates vs number of rounds."""
    if not mine_results:
        print("No MINE results available.")
        return
    
    fig, ax = plt.subplots(figsize=(8, 5.5))
    
    cipher_colors = {'simon': '#E74C3C', 'present': '#3498DB'}
    
    for cipher, mi_dict in mine_results.items():
        rounds = sorted([int(k) for k in mi_dict.keys()])
        mi_values = [mi_dict[str(r)] for r in rounds]
        
        ax.plot(rounds, mi_values,
                color=cipher_colors.get(cipher, 'gray'),
                marker='D', linestyle='-', linewidth=2, markersize=7,
                label=f'{cipher.upper()}')
    
    ax.set_xlabel('Number of Rounds ($r$)')
    ax.set_ylabel('Mutual Information (nats)')
    ax.set_title('MINE: Mutual Information Between Plaintext and Ciphertext')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'mine_mi_vs_rounds.png'),
                bbox_inches='tight', dpi=200)
    plt.close()
    print("Saved: mine_mi_vs_rounds.png")


def plot_combined_summary(results, mine_results, results_dir='results'):
    """Combined summary figure with all key results."""
    ciphers = sorted(set(r['cipher'] for r in results))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    
    # Panel 1: Accuracy vs Rounds (all ciphers, best model)
    ax = axes[0, 0]
    for cipher in ciphers:
        cipher_results = [r for r in results if r['cipher'] == cipher]
        models = sorted(set(r['model'] for r in cipher_results))
        
        for model_name in models:
            model_results = [r for r in cipher_results if r['model'] == model_name]
            model_results.sort(key=lambda x: x['num_rounds'])
            
            rounds = [r['num_rounds'] for r in model_results]
            accs = [r['final_bitwise_accuracy'] for r in model_results]
            
            style = CIPHER_STYLES.get(cipher, '-')
            ax.plot(rounds, accs,
                    color=MODEL_COLORS.get(model_name, 'gray'),
                    marker=MODEL_MARKERS.get(model_name, 'o'),
                    linestyle=style, linewidth=1.5, markersize=5,
                    label=f'{cipher.upper()} — {MODEL_LABELS.get(model_name, model_name)}')
    
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.set_xlabel('Number of Rounds ($r$)')
    ax.set_ylabel('Bitwise Accuracy')
    ax.set_title('(a) Accuracy vs Rounds')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.45, 1.02])
    
    # Panel 2: Hamming Distance vs Rounds
    ax = axes[0, 1]
    for cipher in ciphers:
        cipher_results = [r for r in results if r['cipher'] == cipher]
        models = sorted(set(r['model'] for r in cipher_results))
        
        for model_name in models:
            model_results = [r for r in cipher_results if r['model'] == model_name]
            model_results.sort(key=lambda x: x['num_rounds'])
            
            rounds = [r['num_rounds'] for r in model_results]
            hams = [r['final_hamming_distance'] for r in model_results]
            
            style = CIPHER_STYLES.get(cipher, '-')
            ax.plot(rounds, hams,
                    color=MODEL_COLORS.get(model_name, 'gray'),
                    marker=MODEL_MARKERS.get(model_name, 'o'),
                    linestyle=style, linewidth=1.5, markersize=5,
                    label=f'{cipher.upper()} — {MODEL_LABELS.get(model_name, model_name)}')
    
    ax.set_xlabel('Number of Rounds ($r$)')
    ax.set_ylabel('Avg Hamming Distance')
    ax.set_title('(b) Hamming Distance vs Rounds')
    ax.grid(True, alpha=0.3)
    
    # Panel 3: MINE results
    ax = axes[1, 0]
    if mine_results:
        cipher_colors = {'simon': '#E74C3C', 'present': '#3498DB'}
        for cipher, mi_dict in mine_results.items():
            rounds = sorted([int(k) for k in mi_dict.keys()])
            mi_values = [mi_dict[str(r)] for r in rounds]
            ax.plot(rounds, mi_values,
                    color=cipher_colors.get(cipher, 'gray'),
                    marker='D', linestyle='-', linewidth=2, markersize=7,
                    label=f'{cipher.upper()}')
        ax.legend(loc='best', framealpha=0.9)
    ax.set_xlabel('Number of Rounds ($r$)')
    ax.set_ylabel('Mutual Information (nats)')
    ax.set_title('(c) MINE: MI vs Rounds')
    ax.grid(True, alpha=0.3)
    
    # Panel 4: Summary table
    ax = axes[1, 1]
    ax.axis('off')
    
    # Create summary table data
    table_data = []
    headers = ['Cipher', 'Model', 'r=1 Acc', 'Max r (>0.6)', 'r=max Acc']
    
    for cipher in ciphers:
        cipher_results = [r for r in results if r['cipher'] == cipher]
        models = sorted(set(r['model'] for r in cipher_results))
        
        for model_name in models:
            model_results = [r for r in cipher_results if r['model'] == model_name]
            model_results.sort(key=lambda x: x['num_rounds'])
            
            r1_acc = [r['final_bitwise_accuracy'] for r in model_results if r['num_rounds'] == 1]
            r1_acc = r1_acc[0] if r1_acc else 0
            
            # Find max round with accuracy > 0.6
            good_rounds = [r['num_rounds'] for r in model_results 
                          if r['final_bitwise_accuracy'] > 0.6]
            max_good_r = max(good_rounds) if good_rounds else 0
            
            max_r = max(r['num_rounds'] for r in model_results)
            max_r_acc = [r['final_bitwise_accuracy'] for r in model_results 
                        if r['num_rounds'] == max_r][0]
            
            table_data.append([
                cipher.upper(),
                MODEL_LABELS.get(model_name, model_name),
                f'{r1_acc:.3f}',
                str(max_good_r),
                f'{max_r_acc:.3f}',
            ])
    
    if table_data:
        table = ax.table(cellText=table_data, colLabels=headers,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        ax.set_title('(d) Summary Table', pad=20)
    
    plt.suptitle('Cipher Learnability Study — Summary', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(results_dir, 'combined_summary.png'),
                bbox_inches='tight', dpi=200)
    plt.close()
    print("Saved: combined_summary.png")


def generate_all_plots(results_dir='results'):
    """Generate all plots from saved results."""
    results, mine_results, full_results = load_results(results_dir)
    
    print(f"Loaded {len(results)} experiment results")
    print(f"Loaded MINE results for {len(mine_results)} ciphers")
    
    plot_accuracy_vs_rounds(results, results_dir)
    plot_hamming_vs_rounds(results, results_dir)
    plot_model_comparison_bars(results, results_dir)
    plot_training_curves(full_results, results_dir)
    plot_mine_results(mine_results, results_dir)
    plot_combined_summary(results, mine_results, results_dir)
    
    print(f"\nAll plots saved to {results_dir}/")


if __name__ == '__main__':
    generate_all_plots()
