"""
Training script - Phase 5: CNN+Transformer with 7 Crystal System Regressors
基于Phase 3继承，回归器从101个EG减少到7个晶系
支持学习率调度、早停、检查点恢复和晶系约束
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

import numpy as np
import time
import argparse
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import XRDataset, collate_fn
from src.model import ClassificationModel
from src.regressors import CrystalSystemRegressors
from src.losses import ClassificationLoss, RegressionLoss
from src.crystal_system_constraint import (
    EG_TO_CRYSTAL_SYSTEM,
    CRYSTAL_SYSTEM_TO_INDEX,
    CRYSTAL_SYSTEM_NAMES,
)


class TrainingHistory:
    """Training history recorder"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'train_cls_loss': [],
            'train_reg_loss': [],
            'val_loss': [],
            'val_cls_loss': [],
            'val_reg_loss': [],
            'val_acc': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, train_cls_loss, train_reg_loss, val_loss, val_cls_loss, val_reg_loss, val_acc, lr, epoch_time):
        """Record training history for one epoch"""
        self.history['train_loss'].append(train_loss)
        self.history['train_cls_loss'].append(train_cls_loss)
        self.history['train_reg_loss'].append(train_reg_loss)
        self.history['val_loss'].append(val_loss)
        self.history['val_cls_loss'].append(val_cls_loss)
        self.history['val_reg_loss'].append(val_reg_loss)
        self.history['val_acc'].append(val_acc)
        self.history['learning_rate'].append(lr)
        self.history['epoch_time'].append(epoch_time)
    
    def save_to_json(self, filepath):
        """Save history to JSON file"""
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports'):
        """Plot loss curves"""
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # Total loss
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Total Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'loss_total.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # Classification loss
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['train_cls_loss'], 'b-', label='Training', linewidth=1.5)
        ax2.plot(epochs, self.history['val_cls_loss'], 'r-', label='Validation', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Classification Loss', fontsize=12)
        ax2.set_title('Classification Loss', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'loss_classification.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # Regression loss
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['train_reg_loss'], 'b-', label='Training', linewidth=1.5)
        ax3.plot(epochs, self.history['val_reg_loss'], 'r-', label='Validation', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Regression Loss', fontsize=12)
        ax3.set_title('Regression Loss', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'loss_regression.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        # Validation accuracy
        fig4, ax4 = plt.subplots(figsize=(10, 6))
        ax4.plot(epochs, self.history['val_acc'], 'g-', linewidth=1.5)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Validation Accuracy', fontsize=12)
        ax4.set_title('Validation Accuracy', fontsize=14)
        ax4.grid(True, alpha=0.3)
        fig4.savefig(os.path.join(output_dir, 'accuracy.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        # Summary
        fig5, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='Training', linewidth=1)
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='Validation', linewidth=1)
        axes[0, 0].set_title('Total Loss', fontsize=12)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(epochs, self.history['train_cls_loss'], 'b-', label='Training', linewidth=1)
        axes[0, 1].plot(epochs, self.history['val_cls_loss'], 'r-', label='Validation', linewidth=1)
        axes[0, 1].set_title('Classification Loss', fontsize=12)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(epochs, self.history['train_reg_loss'], 'b-', label='Training', linewidth=1)
        axes[1, 0].plot(epochs, self.history['val_reg_loss'], 'r-', label='Validation', linewidth=1)
        axes[1, 0].set_title('Regression Loss', fontsize=12)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(epochs, self.history['val_acc'], 'g-', linewidth=1.5)
        axes[1, 1].set_title('Validation Accuracy', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)
        
        fig5.suptitle('Training Summary (Phase 5: 7 Crystal System Regressors)', fontsize=14)
        plt.tight_layout()
        fig5.savefig(os.path.join(output_dir, 'training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig5)
        
        print(f"Loss curves saved to: {output_dir}")


def eg_num_to_crystal_system_index(eg_nums):
    """
    将EG编号转换为晶系索引
    
    Args:
        eg_nums: torch.Tensor - EG编号 (B,) 值范围 1-101
    
    Returns:
        crystal_indices: torch.Tensor - 晶系索引 (B,) 值范围 0-6
    """
    device = eg_nums.device
    crystal_indices = torch.zeros_like(eg_nums)
    
    for eg_num in range(1, 102):
        cs = EG_TO_CRYSTAL_SYSTEM.get(eg_num, 'orthorhombic')
        cs_idx = CRYSTAL_SYSTEM_TO_INDEX[cs]
        mask = (eg_nums == eg_num)
        crystal_indices[mask] = cs_idx
    
    return crystal_indices


def save_checkpoint(epoch, classifier, regressors, optimizer_cls, optimizer_reg, scheduler_cls, scheduler_reg, 
                   best_val_loss, best_val_acc, checkpoint_dir='checkpoints'):
    """Save training checkpoint (only latest, overwrite existing)"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'classifier_state_dict': classifier.state_dict(),
        'regressors_state_dict': regressors.state_dict(),
        'optimizer_cls_state_dict': optimizer_cls.state_dict(),
        'optimizer_reg_state_dict': optimizer_reg.state_dict(),
        'scheduler_cls_state_dict': scheduler_cls.state_dict() if scheduler_cls else None,
        'scheduler_reg_state_dict': scheduler_reg.state_dict() if scheduler_reg else None,
        'best_val_loss': best_val_loss,
        'best_val_acc': best_val_acc,
        'timestamp': time.strftime('%Y-%m-%d_%H-%M-%S')
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(checkpoint_path, classifier, regressors, optimizer_cls=None, optimizer_reg=None, 
                    scheduler_cls=None, scheduler_reg=None):
    """Load training checkpoint"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    regressors.load_state_dict(checkpoint['regressors_state_dict'])
    
    if optimizer_cls and checkpoint['optimizer_cls_state_dict']:
        optimizer_cls.load_state_dict(checkpoint['optimizer_cls_state_dict'])
    
    if optimizer_reg and checkpoint['optimizer_reg_state_dict']:
        optimizer_reg.load_state_dict(checkpoint['optimizer_reg_state_dict'])
    
    if scheduler_cls and checkpoint['scheduler_cls_state_dict']:
        scheduler_cls.load_state_dict(checkpoint['scheduler_cls_state_dict'])
    
    if scheduler_reg and checkpoint['scheduler_reg_state_dict']:
        scheduler_reg.load_state_dict(checkpoint['scheduler_reg_state_dict'])
    
    print(f"Resumed from {checkpoint_path}")
    print(f"Resumed to epoch {checkpoint['epoch']}")
    print(f"Best val loss: {checkpoint['best_val_loss']:.4f}")
    print(f"Best val accuracy: {checkpoint['best_val_acc']:.4f}")
    
    return checkpoint


def train_epoch(classifier, regressors, dataloader, cls_loss_fn, reg_loss_fn, 
                optimizer_cls, optimizer_reg, device, lambda_reg=2.0):
    """
    Train for one epoch - Phase 5 strategy
    
    根据样本EG标签转换为晶系索引，仅激活对应晶系回归器
    """
    classifier.train()
    regressors.train()
    
    total_loss = 0.0
    total_cls_loss = 0.0
    total_reg_loss = 0.0
    
    for batch in dataloader:
        theta_norm = batch['theta_norm'].to(device)
        intensity_norm = batch['intensity_norm'].to(device)
        fwhm_norm = batch['fwhm_norm'].to(device)
        d_squared_norm = batch['d_squared_norm'].to(device)
        mask = batch['mask'].to(device)
        target_eg = batch['eg_idx'].to(device)  # 0-100
        target_cell = batch['cell_params'].to(device)
        
        batch_size = theta_norm.size(0)
        
        # ========== 分类器前向传播 ==========
        x_embed = classifier.embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
        x_cnn = classifier.cnn(x_embed)
        x_transformer = classifier.transformer(x_cnn, mask)
        pred_eg = classifier.classifier(x_transformer, mask)
        cls_loss = cls_loss_fn(pred_eg, target_eg)
        
        # ========== 【Phase 5关键修改】EG标签转换为晶系索引 ==========
        # target_eg 是 0-100 的索引，需要转换为 1-101 的EG编号
        eg_nums = target_eg + 1  # (B,) 1-101
        crystal_system_indices = eg_num_to_crystal_system_index(eg_nums)  # (B,) 0-6
        
        # ========== 仅激活对应晶系的回归器 ==========
        pred_cell = regressors(x_embed, crystal_system_indices, mask)  # (B, 6)
        reg_loss = reg_loss_fn(pred_cell, target_cell, target_eg)
        
        # ========== 总损失 ==========
        loss = cls_loss + lambda_reg * reg_loss
        
        # ========== 反向传播 ==========
        optimizer_cls.zero_grad()
        optimizer_reg.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=5.0)
        torch.nn.utils.clip_grad_norm_(regressors.parameters(), max_norm=5.0)
        
        optimizer_cls.step()
        optimizer_reg.step()
        
        # 及时释放梯度追踪，使用.item()获取数值
        total_loss += loss.item() * batch_size
        total_cls_loss += cls_loss.item() * batch_size
        total_reg_loss += reg_loss.item() * batch_size
        
        # 释放中间变量，减少显存占用
        del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
        del target_eg, target_cell, x_embed, x_cnn, x_transformer
        del pred_eg, pred_cell, cls_loss, reg_loss, loss
    
    num_samples = len(dataloader.dataset)
    if num_samples == 0:
        return 0.0, 0.0, 0.0
    avg_loss = total_loss / num_samples
    avg_cls_loss = total_cls_loss / num_samples
    avg_reg_loss = total_reg_loss / num_samples
    
    return avg_loss, avg_cls_loss, avg_reg_loss


def eval_epoch(classifier, regressors, dataloader, cls_loss_fn, reg_loss_fn, 
               device, lambda_reg=2.0):
    """
    Evaluate for one epoch - Phase 5 strategy
    
    Top5 EG→晶系索引→分别激活回归器→损失加权平均
    """
    classifier.eval()
    regressors.eval()
    
    total_loss = 0.0
    total_cls_loss = 0.0
    total_reg_loss = 0.0
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            theta_norm = batch['theta_norm'].to(device)
            intensity_norm = batch['intensity_norm'].to(device)
            fwhm_norm = batch['fwhm_norm'].to(device)
            d_squared_norm = batch['d_squared_norm'].to(device)
            mask = batch['mask'].to(device)
            target_eg = batch['eg_idx'].to(device)  # 0-100
            target_cell = batch['cell_params'].to(device)
            
            batch_size = theta_norm.size(0)
            
            # ========== 分类器前向传播 ==========
            x_embed = classifier.embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            x_cnn = classifier.cnn(x_embed)
            x_transformer = classifier.transformer(x_cnn, mask)
            pred_eg = classifier.classifier(x_transformer, mask)
            cls_loss = cls_loss_fn(pred_eg, target_eg)
            
            # ========== 获取Top5 EG预测 ==========
            eg_probs = torch.softmax(pred_eg, dim=1)
            top5_eg_indices = torch.topk(eg_probs, k=5, dim=1).indices  # (B, 5) 0-100
            top5_weights = torch.gather(eg_probs, dim=1, index=top5_eg_indices)  # (B, 5)
            
            # ========== 【Phase 5关键修改】Top5 EG转换为晶系索引 ==========
            top5_eg_nums = top5_eg_indices + 1  # (B, 5) 1-101
            top5_crystal_indices = torch.zeros_like(top5_eg_indices)
            for i in range(5):
                for j in range(batch_size):
                    eg_num = int(top5_eg_nums[j, i])
                    cs = EG_TO_CRYSTAL_SYSTEM.get(eg_num, 'orthorhombic')
                    top5_crystal_indices[j, i] = CRYSTAL_SYSTEM_TO_INDEX[cs]
            
            # ========== 分别激活每个Top5对应的晶系回归器 ==========
            top5_pred_cells = regressors.forward_top5(x_embed, top5_crystal_indices, mask)  # (B, 5, 6)
            
            # ========== 回归损失计算（加权平均） ==========
            reg_loss = 0.0
            for i in range(5):
                cell_i = top5_pred_cells[:, i, :]  # (B, 6)
                weight_i = top5_weights[:, i]  # (B,)
                # 使用Top5的EG索引计算回归损失
                loss_i = reg_loss_fn(cell_i, target_cell, top5_eg_indices[:, i])
                reg_loss += (weight_i * loss_i).mean()
            
            # 归一化权重
            weight_sum_mean = top5_weights.sum(dim=1).mean()
            if weight_sum_mean > 0:
                reg_loss = reg_loss / weight_sum_mean
            
            # ========== 总损失 ==========
            loss = cls_loss + lambda_reg * reg_loss
            
            total_loss += loss.item() * batch_size
            total_cls_loss += cls_loss.item() * batch_size
            total_reg_loss += reg_loss.item() * batch_size
            
            # 分类准确率
            _, predicted = torch.max(pred_eg, 1)
            total += target_eg.size(0)
            correct += (predicted == target_eg).sum().item()
            
            # 释放中间变量
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_eg, target_cell, x_embed, x_cnn, x_transformer
            del pred_eg, eg_probs, top5_eg_indices, top5_weights
            del top5_pred_cells, top5_crystal_indices, cls_loss, reg_loss, loss
    
    num_samples = len(dataloader.dataset)
    if num_samples == 0:
        return 0.0, 0.0, 0.0, 0.0
    avg_loss = total_loss / num_samples
    avg_cls_loss = total_cls_loss / num_samples
    avg_reg_loss = total_reg_loss / num_samples
    
    accuracy = correct / total if total > 0 else 0.0
    
    return avg_loss, avg_cls_loss, avg_reg_loss, accuracy


def main():
    # ========== 显存优化设置 ==========
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    parser = argparse.ArgumentParser(description='XRD Indexing Model Training - Phase 5 Architecture')
    parser.add_argument('--resume', type=str, default=None, 
                        help='Resume training from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                        help='Checkpoint save directory')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Number of samples to use')
    parser.add_argument('--max_epochs', type=int, default=500,
                        help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-3,
                        help='Weight decay')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='Validation set ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                        help='Test set ratio')
    parser.add_argument('--auto_resume', action='store_true',
                        help='Auto resume from checkpoint')
    parser.add_argument('--no_resume', action='store_true',
                        help='Do not resume training')
    parser.add_argument('--lambda_reg', type=float, default=2.0,
                        help='Weight for regression loss')
    args = parser.parse_args()
    
    # Configuration
    dataset_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv'
    batch_size = args.batch_size
    max_epochs = args.max_epochs
    learning_rate = args.lr
    weight_decay = args.weight_decay
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    num_samples = args.num_samples
    lambda_reg = args.lambda_reg
    
    # Early stopping config
    early_stop_patience = 30
    early_stop_min_delta = 0.0001
    
    # LR scheduler config
    scheduler_type = 'cosine'
    scheduler_patience = 10
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Lambda_reg (regression loss weight): {lambda_reg}")
    print("Phase 5 Architecture: ClassificationModel + CrystalSystemRegressors (7)")
    print("Training Strategy: 按晶系激活回归器")
    print(f"Crystal systems: {', '.join(CRYSTAL_SYSTEM_NAMES)}")
    
    # Load dataset
    print("Loading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=20)
    
    if num_samples is not None and num_samples < len(full_dataset):
        print(f"Limiting dataset size to: {num_samples}")
        indices = list(range(num_samples))
        dataset = torch.utils.data.Subset(full_dataset, indices)
        dataset.num_eg_classes = full_dataset.num_eg_classes
        dataset.eg_labels = full_dataset.eg_labels
    else:
        dataset = full_dataset
    
    # Split dataset
    total_size = len(dataset)
    test_size = int(total_size * test_ratio)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size - test_size
    
    print(f"Total samples: {total_size}")
    print(f"Train set: {train_size}")
    print(f"Validation set: {val_size}")
    print(f"Test set: {test_size}")
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn)
    
    # Create models
    print("\nCreating models...")
    
    # 分类器（与Phase 3相同）
    classifier = ClassificationModel(
        d_model=256, 
        num_eg=dataset.num_eg_classes
    )
    classifier.to(device)
    
    # 7个晶系回归器（Phase 5关键修改）
    regressors = CrystalSystemRegressors(
        d_model=256,
        dropout=0.2
    )
    regressors.to(device)
    
    print(f"分类器参数数量: {sum(p.numel() for p in classifier.parameters() if p.requires_grad):,}")
    print(f"晶系回归器集合参数数量: {sum(p.numel() for p in regressors.parameters() if p.requires_grad):,}")
    print(f"总参数数量: {sum(p.numel() for p in list(classifier.parameters()) + list(regressors.parameters()) if p.requires_grad):,}")
    
    # Create loss functions
    cls_loss_fn = ClassificationLoss()
    reg_loss_fn = RegressionLoss(mae_weight=0.7, mse_weight=0.3, volume_weight=0.1)
    
    # Create optimizers (separate for classifier and regressors)
    optimizer_cls = optim.AdamW(classifier.parameters(), lr=learning_rate, weight_decay=weight_decay)
    optimizer_reg = optim.AdamW(regressors.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Create learning rate schedulers
    warmup_epochs = 10
    
    if scheduler_type == 'cosine':
        cos_T_max = max_epochs - warmup_epochs
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                cos_epoch = epoch - warmup_epochs
                return (1 + math.cos(math.pi * cos_epoch / cos_T_max)) / 2
        
        scheduler_cls = optim.lr_scheduler.LambdaLR(optimizer_cls, lr_lambda=lr_lambda)
        scheduler_reg = optim.lr_scheduler.LambdaLR(optimizer_reg, lr_lambda=lr_lambda)
        print(f"Using Warmup + CosineAnnealingLR scheduler, warmup={warmup_epochs}, T_max={max(max(0, cos_T_max), 1)}")
    else:
        scheduler_cls = ReduceLROnPlateau(optimizer_cls, mode='min', factor=0.5, patience=scheduler_patience, min_lr=1e-6)
        scheduler_reg = ReduceLROnPlateau(optimizer_reg, mode='min', factor=0.5, patience=scheduler_patience, min_lr=1e-6)
        print(f"Using ReduceLROnPlateau scheduler, patience={scheduler_patience}")
    
    # Try to resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    best_val_acc = 0.0
    
    if args.resume:
        checkpoint = load_checkpoint(args.resume, classifier, regressors, optimizer_cls, optimizer_reg, scheduler_cls, scheduler_reg)
        if checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            best_val_acc = checkpoint['best_val_acc']
            print(f"Resuming from epoch {start_epoch}")
    elif os.path.exists(os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')) and not args.no_resume:
        if args.auto_resume:
            checkpoint_path = os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')
            checkpoint = load_checkpoint(checkpoint_path, classifier, regressors, optimizer_cls, optimizer_reg, scheduler_cls, scheduler_reg)
            if checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                best_val_loss = checkpoint['best_val_loss']
                best_val_acc = checkpoint['best_val_acc']
                print(f"Auto-resuming from epoch {start_epoch}")
        else:
            print("Found existing checkpoint. Use --auto_resume to resume or --no_resume to skip")
    
    # Training loop
    print("\nStarting training...")
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = TrainingHistory()
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            train_loss, train_cls_loss, train_reg_loss = train_epoch(
                classifier, regressors, train_loader, cls_loss_fn, reg_loss_fn,
                optimizer_cls, optimizer_reg, device, lambda_reg
            )
            
            val_loss, val_cls_loss, val_reg_loss, val_acc = eval_epoch(
                classifier, regressors, val_loader, cls_loss_fn, reg_loss_fn,
                device, lambda_reg
            )
            
            # 定期清理CUDA缓存，减少显存碎片化
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            if scheduler_type == 'cosine':
                scheduler_cls.step()
                scheduler_reg.step()
            else:
                scheduler_cls.step(val_loss)
                scheduler_reg.step(val_loss)
            
            epoch_time = time.time() - epoch_start_time
            lr = optimizer_cls.param_groups[0]['lr']
            
            history.append(train_loss, train_cls_loss, train_reg_loss, val_loss, val_cls_loss, val_reg_loss, val_acc, lr, epoch_time)
            
            if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                print(f"\nEpoch {epoch+1}/{max_epochs}")
                print(f"Time: {epoch_time:.2f}s | LR: {lr:.6f}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"  - Classification: {train_cls_loss:.4f}")
                print(f"  - Regression: {train_reg_loss:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                print(f"  - Classification: {val_cls_loss:.4f}")
                print(f"  - Regression: {val_reg_loss:.4f}")
                print(f"Val Accuracy: {val_acc:.4f}")
            
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                best_val_acc = val_acc
                os.makedirs('models', exist_ok=True)
                torch.save(classifier.state_dict(), 'models/best_classifier.pth')
                torch.save(regressors.state_dict(), 'models/best_regressors.pth')
                epochs_without_improvement = 0
                if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                    print("Saved best models to models/best_classifier.pth and models/best_regressors.pth")
            else:
                epochs_without_improvement += 1
            
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, classifier, regressors, optimizer_cls, optimizer_reg, 
                               scheduler_cls, scheduler_reg, best_val_loss, best_val_acc, args.checkpoint_dir)
            
            if epochs_without_improvement >= early_stop_patience:
                print(f"\nEarly stopping triggered: {early_stop_patience} epochs without improvement")
                print(f"Best val loss: {best_val_loss:.4f}")
                print(f"Best val accuracy: {best_val_acc:.4f}")
                save_checkpoint(epoch, classifier, regressors, optimizer_cls, optimizer_reg, 
                               scheduler_cls, scheduler_reg, best_val_loss, best_val_acc, args.checkpoint_dir)
                os.makedirs('models', exist_ok=True)
                torch.save(classifier.state_dict(), 'models/best_classifier_final.pth')
                torch.save(regressors.state_dict(), 'models/best_regressors_final.pth')
                print("Saved final model weights")
                break
        
        else:
            save_checkpoint(max_epochs - 1, classifier, regressors, optimizer_cls, optimizer_reg, 
                           scheduler_cls, scheduler_reg, best_val_loss, best_val_acc, args.checkpoint_dir)
            os.makedirs('models', exist_ok=True)
            torch.save(classifier.state_dict(), 'models/best_classifier_final.pth')
            torch.save(regressors.state_dict(), 'models/best_regressors_final.pth')
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, classifier, regressors, optimizer_cls, optimizer_reg, 
                       scheduler_cls, scheduler_reg, best_val_loss, best_val_acc, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history_path = os.path.join('./reports', f'training_history_interrupted_{timestamp}.json')
        history.save_to_json(history_path)
        history.plot_losses('./reports')
        print("Checkpoint and history saved. Training paused.")
        return
    
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        print("Saving checkpoint...")
        save_checkpoint(epoch, classifier, regressors, optimizer_cls, optimizer_reg, 
                       scheduler_cls, scheduler_reg, best_val_loss, best_val_acc, args.checkpoint_dir)
        print("Checkpoint saved")
        raise
    
    total_time = time.time() - training_start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    
    print(f"\nTraining complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best val accuracy: {best_val_acc:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history_path = os.path.join('./reports', f'training_history_{timestamp}.json')
    history.save_to_json(history_path)
    print(f"Training history saved to: {history_path}")
    
    history.plot_losses('./reports')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting test set evaluation...")
    print("=" * 60)
    
    # 加载最佳模型权重
    print("\nLoading best model weights for evaluation...")
    classifier.load_state_dict(torch.load('models/best_classifier.pth', map_location=device))
    regressors.load_state_dict(torch.load('models/best_regressors.pth', map_location=device))
    
    # 创建评估器
    from src.evaluation import Phase5ModelEvaluator
    evaluator = Phase5ModelEvaluator(classifier, regressors, test_loader, device)
    
    # 执行评估
    test_results = evaluator.evaluate()
    
    # 生成并打印报告
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION REPORT")
    print("=" * 60)
    test_report = evaluator.generate_report(test_results)
    print(test_report)
    
    # 保存测试报告
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    test_report_path = os.path.join('./reports', f'test_evaluation_report_{timestamp}.txt')
    evaluator.save_report(test_results, output_dir='./reports', filename=f'test_evaluation_report_{timestamp}.txt')
    
    print("\nPhase 5 training complete!")


if __name__ == '__main__':
    main()
