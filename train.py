"""
Training pipeline for cipher learnability experiments.
Handles model training with BCE loss, Adam optimizer, learning rate scheduling,
early stopping, and metric logging.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time
from evaluate import bitwise_accuracy, hamming_distance


def create_dataloader(P_bits, C_bits, batch_size=256, shuffle=True):
    """Create a PyTorch DataLoader from bit arrays."""
    X = torch.FloatTensor(P_bits)
    Y = torch.FloatTensor(C_bits)
    dataset = TensorDataset(X, Y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(model, train_data, test_data, config=None, device='cpu', verbose=True):
    """
    Train a model on cipher data.
    
    Args:
        model: PyTorch model
        train_data: dict with 'P_bits', 'C_bits'
        test_data: dict with 'P_bits', 'C_bits'
        config: dict with training hyperparameters
        device: computation device
        verbose: whether to print progress
        
    Returns:
        dict with training history and final metrics
    """
    if config is None:
        config = {}
    
    # Hyperparameters
    lr = config.get('lr', 1e-3)
    epochs = config.get('epochs', 50)
    batch_size = config.get('batch_size', 256)
    patience = config.get('patience', 10)
    min_delta = config.get('min_delta', 1e-4)
    
    model = model.to(device)
    
    # Create dataloaders
    train_loader = create_dataloader(train_data['P_bits'], train_data['C_bits'], 
                                      batch_size=batch_size, shuffle=True)
    test_loader = create_dataloader(test_data['P_bits'], test_data['C_bits'], 
                                     batch_size=batch_size, shuffle=False)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                                       patience=5, min_lr=1e-6)
    
    # Training history
    history = {
        'train_loss': [],
        'test_loss': [],
        'train_bitwise_acc': [],
        'test_bitwise_acc': [],
        'train_hamming': [],
        'test_hamming': [],
    }
    
    # Early stopping
    best_test_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # --- Training ---
        model.train()
        train_losses = []
        train_preds = []
        train_targets = []
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            train_preds.append(outputs.detach().cpu().numpy())
            train_targets.append(targets.cpu().numpy())
        
        # --- Evaluation ---
        model.eval()
        test_losses = []
        test_preds = []
        test_targets = []
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                test_losses.append(loss.item())
                test_preds.append(outputs.cpu().numpy())
                test_targets.append(targets.cpu().numpy())
        
        # Compute metrics
        train_loss = np.mean(train_losses)
        test_loss = np.mean(test_losses)
        
        all_train_preds = np.concatenate(train_preds)
        all_train_targets = np.concatenate(train_targets)
        all_test_preds = np.concatenate(test_preds)
        all_test_targets = np.concatenate(test_targets)
        
        train_acc = bitwise_accuracy(all_train_preds, all_train_targets)
        test_acc = bitwise_accuracy(all_test_preds, all_test_targets)
        train_ham = hamming_distance(all_train_preds, all_train_targets)
        test_ham = hamming_distance(all_test_preds, all_test_targets)
        
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['train_bitwise_acc'].append(train_acc)
        history['test_bitwise_acc'].append(test_acc)
        history['train_hamming'].append(train_ham)
        history['test_hamming'].append(test_ham)
        
        # Learning rate scheduling
        scheduler.step(test_loss)
        
        # Early stopping check
        if test_loss < best_test_loss - min_delta:
            best_test_loss = test_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
                  f"Hamming: {test_ham:.2f} | "
                  f"Time: {elapsed:.1f}s")
        
        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch+1}")
            break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Final evaluation
    model.eval()
    final_preds = []
    final_targets = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            final_preds.append(outputs.cpu().numpy())
            final_targets.append(targets.numpy())
    
    final_preds = np.concatenate(final_preds)
    final_targets = np.concatenate(final_targets)
    
    total_time = time.time() - start_time
    
    results = {
        'history': history,
        'final_bitwise_accuracy': float(bitwise_accuracy(final_preds, final_targets)),
        'final_hamming_distance': float(hamming_distance(final_preds, final_targets)),
        'training_time': total_time,
        'epochs_trained': len(history['train_loss']),
    }
    
    return results
