"""
Evaluation metrics for cipher learnability experiments.
- Bitwise accuracy
- Hamming distance
- Per-bit accuracy breakdown
"""

import numpy as np
import torch


def bitwise_accuracy(predictions, targets):
    """
    Compute bitwise accuracy: fraction of correctly predicted bits.
    
    Args:
        predictions: (N, block_size) predicted bit probabilities or binary values
        targets: (N, block_size) true bit values
        
    Returns:
        float: bitwise accuracy in [0, 1]
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    pred_bits = (predictions > 0).astype(np.float32)
    return np.mean(pred_bits == targets)


def hamming_distance(predictions, targets):
    """
    Compute average Hamming distance between predicted and true ciphertexts.
    
    Args:
        predictions: (N, block_size) predicted bit probabilities or binary values
        targets: (N, block_size) true bit values
        
    Returns:
        float: average Hamming distance
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    pred_bits = (predictions > 0).astype(np.float32)
    return np.mean(np.sum(pred_bits != targets, axis=1))


def per_bit_accuracy(predictions, targets):
    """
    Compute accuracy for each individual bit position.
    
    Args:
        predictions: (N, block_size) predicted bit probabilities
        targets: (N, block_size) true bit values
        
    Returns:
        (block_size,) array of per-bit accuracies
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    pred_bits = (predictions > 0).astype(np.float32)
    return np.mean(pred_bits == targets, axis=0)


def exact_match_accuracy(predictions, targets):
    """
    Compute exact match accuracy: fraction of samples where ALL bits match.
    
    Args:
        predictions: (N, block_size) predicted bit probabilities
        targets: (N, block_size) true bit values
        
    Returns:
        float: exact match accuracy in [0, 1]
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    pred_bits = (predictions > 0).astype(np.float32)
    return np.mean(np.all(pred_bits == targets, axis=1))


def evaluate_model(model, dataloader, device='cpu'):
    """
    Evaluate a model on a dataset and compute all metrics.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader with (input, target) pairs
        device: computation device
        
    Returns:
        dict of metrics
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    return {
        'bitwise_accuracy': float(bitwise_accuracy(all_preds, all_targets)),
        'hamming_distance': float(hamming_distance(all_preds, all_targets)),
        'exact_match_accuracy': float(exact_match_accuracy(all_preds, all_targets)),
        'per_bit_accuracy': per_bit_accuracy(all_preds, all_targets).tolist(),
    }
