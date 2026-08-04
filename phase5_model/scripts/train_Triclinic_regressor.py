"""
三斜晶系回归器独立训练脚本 - Phase 5
仅训练triclinic晶系的CNN+Transformer回归器

无对称性硬约束：
- 三斜晶系优化全部6个参数 a, b, c, α, β, γ
- 回归头输出维度 = 6
- 训练/验证/测试全程使用6维输出

Embedding与Regressor联合训练：
- Embedding学习率 = regressor学习率 × 0.3
- 同时优化特征嵌入和晶胞参数回归
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split, Sampler

import numpy as np
import random
import time
import argparse
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import XRDataset, collate_fn
from src.model import MultiFeatureEmbedding
from src.triclinic_regressor import TriclinicRegressor, count_parameters
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 三斜晶系对应的EG编号 (1-101)
TRICLINIC_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'triclinic']
TRICLINIC_EG_INDICES = [eg - 1 for eg in TRICLINIC_EG_NUMS]  # 0-100 索引


class TriclinicTrainingHistory:
    """三斜晶系回归器训练历史"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae_a': [],
            'val_mae_b': [],
            'val_mae_c': [],
            'val_mae_alpha': [],
            'val_mae_beta': [],
            'val_mae_gamma': [],
            'val_rmse_a': [],
            'val_rmse_b': [],
            'val_rmse_c': [],
            'val_rmse_alpha': [],
            'val_rmse_beta': [],
            'val_rmse_gamma': [],
            'val_r2_a': [],
            'val_r2_b': [],
            'val_r2_c': [],
            'val_r2_alpha': [],
            'val_r2_beta': [],
            'val_r2_gamma': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, val_loss, val_mae_a, val_mae_b, val_mae_c, val_mae_alpha, val_mae_beta, val_mae_gamma,
               val_rmse_a, val_rmse_b, val_rmse_c, val_rmse_alpha, val_rmse_beta, val_rmse_gamma,
               val_r2_a, val_r2_b, val_r2_c, val_r2_alpha, val_r2_beta, val_r2_gamma, lr, epoch_time):
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['val_mae_a'].append(float(val_mae_a))
        self.history['val_mae_b'].append(float(val_mae_b))
        self.history['val_mae_c'].append(float(val_mae_c))
        self.history['val_mae_alpha'].append(float(val_mae_alpha))
        self.history['val_mae_beta'].append(float(val_mae_beta))
        self.history['val_mae_gamma'].append(float(val_mae_gamma))
        self.history['val_rmse_a'].append(float(val_rmse_a))
        self.history['val_rmse_b'].append(float(val_rmse_b))
        self.history['val_rmse_c'].append(float(val_rmse_c))
        self.history['val_rmse_alpha'].append(float(val_rmse_alpha))
        self.history['val_rmse_beta'].append(float(val_rmse_beta))
        self.history['val_rmse_gamma'].append(float(val_rmse_gamma))
        self.history['val_r2_a'].append(float(val_r2_a))
        self.history['val_r2_b'].append(float(val_r2_b))
        self.history['val_r2_c'].append(float(val_r2_c))
        self.history['val_r2_alpha'].append(float(val_r2_alpha))
        self.history['val_r2_beta'].append(float(val_r2_beta))
        self.history['val_r2_gamma'].append(float(val_r2_gamma))
        self.history['learning_rate'].append(float(lr))
        self.history['epoch_time'].append(float(epoch_time))
    
    def save_to_json(self, filepath):
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports_triclinic'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Triclinic Regressor Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'triclinic_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # MAE / RMSE 曲线 (a)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Error (Angstrom)', fontsize=12)
        ax2.set_title('Triclinic Regressor - Parameter a', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'triclinic_mae_rmse_a.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # MAE / RMSE 曲线 (b)
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['val_mae_b'], 'g-', label='MAE(b)', linewidth=1.5)
        ax3.plot(epochs, self.history['val_rmse_b'], 'orange', label='RMSE(b)', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Error (Angstrom)', fontsize=12)
        ax3.set_title('Triclinic Regressor - Parameter b', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'triclinic_mae_rmse_b.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        # MAE / RMSE 曲线 (c)
        fig4, ax4 = plt.subplots(figsize=(10, 6))
        ax4.plot(epochs, self.history['val_mae_c'], 'g-', label='MAE(c)', linewidth=1.5)
        ax4.plot(epochs, self.history['val_rmse_c'], 'orange', label='RMSE(c)', linewidth=1.5)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Error (Angstrom)', fontsize=12)
        ax4.set_title('Triclinic Regressor - Parameter c', fontsize=14)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        fig4.savefig(os.path.join(output_dir, 'triclinic_mae_rmse_c.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        # MAE / RMSE 曲线 (α)
        fig5, ax5 = plt.subplots(figsize=(10, 6))
        ax5.plot(epochs, self.history['val_mae_alpha'], 'g-', label='MAE(α)', linewidth=1.5)
        ax5.plot(epochs, self.history['val_rmse_alpha'], 'orange', label='RMSE(α)', linewidth=1.5)
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('Error (degree)', fontsize=12)
        ax5.set_title('Triclinic Regressor - Angle α', fontsize=14)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        fig5.savefig(os.path.join(output_dir, 'triclinic_mae_rmse_alpha.png'), dpi=150, bbox_inches='tight')
        plt.close(fig5)
        
        # MAE / RMSE 曲线 (β)
        fig6, ax6 = plt.subplots(figsize=(10, 6))
        ax6.plot(epochs, self.history['val_mae_beta'], 'g-', label='MAE(β)', linewidth=1.5)
        ax6.plot(epochs, self.history['val_rmse_beta'], 'orange', label='RMSE(β)', linewidth=1.5)
        ax6.set_xlabel('Epoch', fontsize=12)
        ax6.set_ylabel('Error (degree)', fontsize=12)
        ax6.set_title('Triclinic Regressor - Angle β', fontsize=14)
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        fig6.savefig(os.path.join(output_dir, 'triclinic_mae_rmse_beta.png'), dpi=150, bbox_inches='tight')
        plt.close(fig6)
        
        # MAE / RMSE 曲线 (γ)
        fig7, ax7 = plt.subplots(figsize=(10, 6))
        ax7.plot(epochs, self.history['val_mae_gamma'], 'g-', label='MAE(γ)', linewidth=1.5)
        ax7.plot(epochs, self.history['val_rmse_gamma'], 'orange', label='RMSE(γ)', linewidth=1.5)
        ax7.set_xlabel('Epoch', fontsize=12)
        ax7.set_ylabel('Error (degree)', fontsize=12)
        ax7.set_title('Triclinic Regressor - Angle γ', fontsize=14)
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        fig7.savefig(os.path.join(output_dir, 'triclinic_mae_rmse_gamma.png'), dpi=150, bbox_inches='tight')
        plt.close(fig7)
        
        # R² 曲线
        fig8, ax8 = plt.subplots(figsize=(10, 6))
        ax8.plot(epochs, self.history['val_r2_a'], 'b-', label='R²(a)', linewidth=1.5)
        ax8.plot(epochs, self.history['val_r2_b'], 'r-', label='R²(b)', linewidth=1.5)
        ax8.plot(epochs, self.history['val_r2_c'], 'g-', label='R²(c)', linewidth=1.5)
        ax8.plot(epochs, self.history['val_r2_alpha'], 'orange', label='R²(α)', linewidth=1.5)
        ax8.plot(epochs, self.history['val_r2_beta'], 'purple', label='R²(β)', linewidth=1.5)
        ax8.plot(epochs, self.history['val_r2_gamma'], 'brown', label='R²(γ)', linewidth=1.5)
        ax8.set_xlabel('Epoch', fontsize=12)
        ax8.set_ylabel('R²', fontsize=12)
        ax8.set_title('Triclinic Regressor - R²', fontsize=14)
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        fig8.savefig(os.path.join(output_dir, 'triclinic_r2.png'), dpi=150, bbox_inches='tight')
        plt.close(fig8)
        
        # 汇总图
        fig9, axes = plt.subplots(3, 3, figsize=(18, 14))
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='Training', linewidth=1)
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='Validation', linewidth=1)
        axes[0, 0].set_title('Loss', fontsize=12)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        axes[0, 1].plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        axes[0, 1].set_title('Parameter a Error', fontsize=12)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[0, 2].plot(epochs, self.history['val_mae_b'], 'g-', label='MAE(b)', linewidth=1.5)
        axes[0, 2].plot(epochs, self.history['val_rmse_b'], 'orange', label='RMSE(b)', linewidth=1.5)
        axes[0, 2].set_title('Parameter b Error', fontsize=12)
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        axes[1, 0].plot(epochs, self.history['val_mae_c'], 'g-', label='MAE(c)', linewidth=1.5)
        axes[1, 0].plot(epochs, self.history['val_rmse_c'], 'orange', label='RMSE(c)', linewidth=1.5)
        axes[1, 0].set_title('Parameter c Error', fontsize=12)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(epochs, self.history['val_mae_alpha'], 'g-', label='MAE(α)', linewidth=1.5)
        axes[1, 1].plot(epochs, self.history['val_rmse_alpha'], 'orange', label='RMSE(α)', linewidth=1.5)
        axes[1, 1].set_title('Angle α Error', fontsize=12)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[1, 2].plot(epochs, self.history['val_mae_beta'], 'g-', label='MAE(β)', linewidth=1.5)
        axes[1, 2].plot(epochs, self.history['val_rmse_beta'], 'orange', label='RMSE(β)', linewidth=1.5)
        axes[1, 2].set_title('Angle β Error', fontsize=12)
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        axes[2, 0].plot(epochs, self.history['val_mae_gamma'], 'g-', label='MAE(γ)', linewidth=1.5)
        axes[2, 0].plot(epochs, self.history['val_rmse_gamma'], 'orange', label='RMSE(γ)', linewidth=1.5)
        axes[2, 0].set_title('Angle γ Error', fontsize=12)
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
        
        axes[2, 1].plot(epochs, self.history['val_r2_a'], 'b-', label='R²(a)', linewidth=1.5)
        axes[2, 1].plot(epochs, self.history['val_r2_b'], 'r-', label='R²(b)', linewidth=1.5)
        axes[2, 1].plot(epochs, self.history['val_r2_c'], 'g-', label='R²(c)', linewidth=1.5)
        axes[2, 1].plot(epochs, self.history['val_r2_alpha'], 'orange', label='R²(α)', linewidth=1.5)
        axes[2, 1].plot(epochs, self.history['val_r2_beta'], 'purple', label='R²(β)', linewidth=1.5)
        axes[2, 1].plot(epochs, self.history['val_r2_gamma'], 'brown', label='R²(γ)', linewidth=1.5)
        axes[2, 1].set_title('R²', fontsize=12)
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
        
        axes[2, 2].axis('off')
        
        fig9.suptitle('Triclinic Regressor Training Summary', fontsize=14)
        plt.tight_layout()
        fig9.savefig(os.path.join(output_dir, 'triclinic_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig9)
        
        print(f"Triclinic regressor plots saved to: {output_dir}")


def filter_triclinic_samples(dataset):
    """从数据集中筛选triclinic晶系样本（pandas向量化过滤，避免逐个加载样本）"""
    triclinic_eg_nums = set()
    for eg_num in range(1, 102):
        if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'triclinic':
            triclinic_eg_nums.add(eg_num)
    
    df = dataset.dataset_df
    # 提取EG编号数字
    eg_nums = df['eg_id'].apply(lambda x: int(x.replace('EG', '')))
    # 向量化筛选
    triclinic_indices = eg_nums[eg_nums.isin(triclinic_eg_nums)].index.tolist()
    return triclinic_indices


class EGStratifiedSampler(Sampler):
    """按EG分层采样，确保每个batch都有代表性"""
    def __init__(self, dataset, batch_size, num_replicas=None, rank=None, shuffle=True, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.num_replicas = num_replicas or 1
        self.rank = rank or 0
        
        # 处理Subset：获取底层dataset和全局索引
        if hasattr(dataset, 'indices'):
            base_dataset = dataset.dataset
            global_indices = list(dataset.indices)
        else:
            base_dataset = dataset
            global_indices = list(range(len(dataset)))
        
        # 直接从DataFrame获取EG标签，避免逐个加载样本
        df = base_dataset.dataset_df
        self.eg_labels = np.array([df.iloc[i]['eg_id'] for i in global_indices])
        
        # 按EG分组（使用局部索引）
        self.eg_groups = {}
        for local_idx, eg in enumerate(self.eg_labels):
            if eg not in self.eg_groups:
                self.eg_groups[eg] = []
            self.eg_groups[eg].append(local_idx)
        
        self.num_samples = len(dataset)
    
    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        
        indices = []
        for eg, group in self.eg_groups.items():
            group_list = list(group)
            if self.shuffle:
                # 使用确定性的随机打乱
                perm = torch.randperm(len(group_list), generator=g).tolist()
                group_list = [group_list[i] for i in perm]
            indices.extend(group_list)
        
        if self.shuffle:
            # 整体打乱，但保持EG分布
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]
        
        return iter(indices)
    
    def __len__(self):
        return self.num_samples


def save_checkpoint(epoch, embedding, model, optimizer, scheduler, best_val_loss, checkpoint_dir='checkpoints_triclinic'):
    """保存检查点"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'embedding_state_dict': embedding.state_dict(),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_val_loss': best_val_loss,
        'timestamp': time.strftime('%Y-%m-%d_%H-%M-%S')
    }
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(checkpoint_path, embedding, model, optimizer=None, scheduler=None):
    """加载检查点"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    embedding.load_state_dict(checkpoint['embedding_state_dict'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and checkpoint.get('optimizer_state_dict'):
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Resumed from {checkpoint_path}")
    print(f"Resumed to epoch {checkpoint['epoch']}")
    print(f"Best val loss: {checkpoint['best_val_loss']:.4f}")
    
    return checkpoint


def triclinic_loss_fn(pred_abcabc, target_cell, device, target_stats=None, volume_loss_weight=0.05):
    """
    三斜晶系专属损失函数（z-score归一化版本）
    
    使用z-score归一化使各参数loss尺度一致，平衡边长:角度 = 1:1
    组合损失：0.65*MAE + 0.30*MSE + volume_w*Volume + 1e-6*Variance + 0.02*Corr
    
    Args:
        pred_abcabc: (B, 6) - 预测的参数 [a, b, c, α, β, γ]（原始尺度）
        target_cell: (B, 6) - 真实晶胞参数 [a, b, c, alpha, beta, gamma]（原始尺度）
        device: 计算设备
        target_stats: dict - 包含 'mean'(6,) 和 'std'(6,)，用于z-score归一化
        volume_loss_weight: float - 体积损失权重 (两阶段训练: 阶段1=0, 阶段2=0.05)
    """
    # 提取std用于z-score归一化
    if target_stats is not None:
        std = target_stats['std']  # (6,)
    else:
        std = torch.ones(6, device=device)
    # 提取各参数的std标量
    std_a = std[0]
    std_b = std[1]
    std_c = std[2]
    std_alpha = std[3]
    std_beta = std[4]
    std_gamma = std[5]

    target_a = target_cell[:, 0:1]  # (B, 1)
    target_b = target_cell[:, 1:2]  # (B, 1)
    target_c = target_cell[:, 2:3]  # (B, 1)
    target_alpha = target_cell[:, 3:4]  # (B, 1)
    target_beta = target_cell[:, 4:5]  # (B, 1)
    target_gamma = target_cell[:, 5:6]  # (B, 1)

    pred_a = pred_abcabc[:, 0:1]  # (B, 1)
    pred_b = pred_abcabc[:, 1:2]  # (B, 1)
    pred_c = pred_abcabc[:, 2:3]  # (B, 1)
    pred_alpha = pred_abcabc[:, 3:4]  # (B, 1)
    pred_beta = pred_abcabc[:, 4:5]  # (B, 1)
    pred_gamma = pred_abcabc[:, 5:6]  # (B, 1)

    # ========== 1. z-score归一化损失（无纲量，各参数尺度一致） ==========
    # 边长 a/b/c 用 MAE (z-score归一化)
    norm_mae_a = torch.mean(torch.abs(pred_a - target_a)) / std_a
    norm_mae_b = torch.mean(torch.abs(pred_b - target_b)) / std_b
    norm_mae_c = torch.mean(torch.abs(pred_c - target_c)) / std_c
    # 角度 α/β/γ 用 Huber Loss (z-score归一化) — std 达 41°, L1 易收敛到中位数
    # Huber 在误差大时给更强梯度, 帮助模型跳出"猜均值"局部最优
    huber_delta = 1.0  # z-score 后 |err|<1 时 L2, 否则 L1
    norm_huber_alpha = F.huber_loss(pred_alpha / std_alpha, target_alpha / std_alpha, reduction='mean', delta=huber_delta)
    norm_huber_beta  = F.huber_loss(pred_beta  / std_beta,  target_beta  / std_beta,  reduction='mean', delta=huber_delta)
    norm_huber_gamma = F.huber_loss(pred_gamma / std_gamma, target_gamma / std_gamma, reduction='mean', delta=huber_delta)

    # 平衡权重：边长:角度 = 1:1，每个参数 1/6
    mae_loss = (norm_mae_a + norm_mae_b + norm_mae_c +
                norm_huber_alpha + norm_huber_beta + 2 * norm_huber_gamma) / 7

    # ========== 2. z-score归一化MSE损失（仅a/b/c，角度用MAE-only） ==========
    norm_mse_a = torch.mean(((pred_a - target_a) / std_a) ** 2)
    norm_mse_b = torch.mean(((pred_b - target_b) / std_b) ** 2)
    norm_mse_c = torch.mean(((pred_c - target_c) / std_c) ** 2)
    mse_loss = (norm_mse_a + norm_mse_b + norm_mse_c) / 3.0

    # ========== 3. 体积损失（原始尺度，权重设为0，单EG不需要） ==========
    cos_alpha = torch.cos(torch.deg2rad(target_alpha.squeeze(-1)))
    cos_beta = torch.cos(torch.deg2rad(target_beta.squeeze(-1)))
    cos_gamma = torch.cos(torch.deg2rad(target_gamma.squeeze(-1)))
    true_vol_factor = 1 - cos_alpha**2 - cos_beta**2 - cos_gamma**2 + 2 * cos_alpha * cos_beta * cos_gamma
    true_vol_factor = torch.clamp(true_vol_factor, min=1e-8)
    true_vol = target_a.squeeze(-1) * target_b.squeeze(-1) * target_c.squeeze(-1) * torch.sqrt(true_vol_factor)

    pred_cos_alpha = torch.cos(torch.deg2rad(pred_alpha.squeeze(-1)))
    pred_cos_beta = torch.cos(torch.deg2rad(pred_beta.squeeze(-1)))
    pred_cos_gamma = torch.cos(torch.deg2rad(pred_gamma.squeeze(-1)))
    pred_vol_factor = 1 - pred_cos_alpha**2 - pred_cos_beta**2 - pred_cos_gamma**2 + 2 * pred_cos_alpha * pred_cos_beta * pred_cos_gamma
    pred_vol_factor = torch.clamp(pred_vol_factor, min=1e-8)
    pred_vol = pred_a.squeeze(-1) * pred_b.squeeze(-1) * pred_c.squeeze(-1) * torch.sqrt(pred_vol_factor)
    volume_loss = torch.mean(((pred_vol - true_vol) / (true_vol.abs() + 1e-8)) ** 2)

    # ========== 4. 方差匹配损失（单EG分布窄，权重降至1e-6） ==========
    pred_a_std = torch.std(pred_a, unbiased=False)
    pred_b_std = torch.std(pred_b, unbiased=False)
    pred_c_std = torch.std(pred_c, unbiased=False)
    pred_alpha_std = torch.std(pred_alpha, unbiased=False)
    pred_beta_std = torch.std(pred_beta, unbiased=False)
    pred_gamma_std = torch.std(pred_gamma, unbiased=False)
    # 单EG场景下目标方差很小，不强制预测方差接近某个值
    variance_loss = (torch.abs(pred_a_std) +
                     torch.abs(pred_b_std) +
                     torch.abs(pred_c_std) +
                     torch.abs(pred_alpha_std) +
                     torch.abs(pred_beta_std) +
                     torch.abs(pred_gamma_std)) / 6.0

    # ========== 5. 相关性损失（单EG分布窄，权重降至0.02） ==========
    def correlation_loss(pred, target):
        pred_centered = pred - torch.mean(pred)
        target_centered = target - torch.mean(target)
        cov = torch.mean(pred_centered * target_centered)
        pred_std = torch.sqrt(torch.mean(pred_centered ** 2) + 1e-8)
        target_std = torch.sqrt(torch.mean(target_centered ** 2) + 1e-8)
        corr = cov / (pred_std * target_std)
        corr = torch.clamp(corr, -1.0, 1.0)
        return torch.relu(0.5 - corr) * 2.0

    corr_loss = (correlation_loss(pred_a, target_a) +
                 correlation_loss(pred_b, target_b) +
                 correlation_loss(pred_c, target_c) +
                 correlation_loss(pred_alpha, target_alpha) +
                 correlation_loss(pred_beta, target_beta) +
                 correlation_loss(pred_gamma, target_gamma)) / 6

    # ========== 组合损失 ==========
    # 改进: MSE 权重 0.10 → 0.30 (MSE 对偏离均值的预测惩罚更重, 抑制"猜均值"局部最优)
    # MAE 权重 0.85 → 0.65 以保持总权重 ≈ 1.0
    # volume_loss_weight: 两阶段训练阶段1=0 (角度被冻结在10°, 体积因子≈0, 噪声梯度),
    #                     阶段2=0.05 (角度解冻后启用物理约束)
    loss = 0.65 * mae_loss + 0.30 * mse_loss + volume_loss_weight * volume_loss + 1e-6 * variance_loss + 0.02 * corr_loss

    return loss


def train_epoch(embedding, regressor, dataloader, device, optimizer, max_grad_norm=5.0, target_stats=None, freeze_angle=False, volume_loss_weight=0.05):
    """训练一个epoch
    
    Args:
        freeze_angle: bool - 若为True, 角度输出detach, 不产生角度梯度 (两阶段训练阶段1)
        volume_loss_weight: float - 体积损失权重 (阶段1=0, 阶段2=0.05)
    """
    embedding.train()
    regressor.train()
    
    total_loss = 0.0
    num_samples = 0
    total_embedding_grad_norm = 0.0
    total_regressor_grad_norm = 0.0
    num_batches = 0
    
    for batch in dataloader:
        theta_norm = batch['theta_norm'].to(device)
        intensity_norm = batch['intensity_norm'].to(device)
        fwhm_norm = batch['fwhm_norm'].to(device)
        d_squared_norm = batch['d_squared_norm'].to(device)
        mask = batch['mask'].to(device)
        target_cell = batch['cell_params'].to(device)
        
        batch_size = theta_norm.size(0)
        
        # ========== 数据增强 ==========
        noise_intensity = torch.randn_like(intensity_norm) * 0.02
        noise_theta = torch.randn_like(theta_norm) * 0.005
        intensity_norm = intensity_norm + noise_intensity * mask
        theta_norm = theta_norm + noise_theta * mask
        
        scale_intensity = torch.empty(batch_size, 1, device=device).uniform_(0.9, 1.1)
        intensity_norm = intensity_norm * scale_intensity
        
        # 特征值嵌入（embedding参与训练）
        x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
        
        # 回归器前向传播（输出6维 [a, b, c, α, β, γ]）
        pred_abcabc = regressor(x_embed, mask, freeze_angle=freeze_angle)  # (B, 6)
        
        # 计算损失 (volume_loss_weight 随训练阶段变化)
        loss = triclinic_loss_fn(pred_abcabc, target_cell, device, target_stats, volume_loss_weight=volume_loss_weight)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        all_params = list(embedding.parameters()) + list(regressor.parameters())
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=max_grad_norm)
        
        # 记录梯度norm
        embed_grad_norm = 0.0
        for p in embedding.parameters():
            if p.grad is not None:
                embed_grad_norm += p.grad.data.norm(2).item() ** 2
        embed_grad_norm = embed_grad_norm ** 0.5
        
        regr_grad_norm = 0.0
        for p in regressor.parameters():
            if p.grad is not None:
                regr_grad_norm += p.grad.data.norm(2).item() ** 2
        regr_grad_norm = regr_grad_norm ** 0.5
        
        total_embedding_grad_norm += embed_grad_norm
        total_regressor_grad_norm += regr_grad_norm
        num_batches += 1
        
        optimizer.step()
        
        total_loss += loss.item() * batch_size
        num_samples += batch_size
        
        del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
        del target_cell, x_embed, pred_abcabc, loss
    
    avg_embed_grad = total_embedding_grad_norm / num_batches if num_batches > 0 else 0.0
    avg_regr_grad = total_regressor_grad_norm / num_batches if num_batches > 0 else 0.0
    return total_loss / num_samples if num_samples > 0 else 0.0, avg_embed_grad, avg_regr_grad


def eval_epoch(embedding, regressor, dataloader, device, target_stats=None):
    """验证一个epoch，返回损失和全部6个参数的指标"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_pred_b = []
    all_pred_c = []
    all_pred_alpha = []
    all_pred_beta = []
    all_pred_gamma = []
    all_target_a = []
    all_target_b = []
    all_target_c = []
    all_target_alpha = []
    all_target_beta = []
    all_target_gamma = []
    
    with torch.no_grad():
        for batch in dataloader:
            theta_norm = batch['theta_norm'].to(device)
            intensity_norm = batch['intensity_norm'].to(device)
            fwhm_norm = batch['fwhm_norm'].to(device)
            d_squared_norm = batch['d_squared_norm'].to(device)
            mask = batch['mask'].to(device)
            target_cell = batch['cell_params'].to(device)
            
            batch_size = theta_norm.size(0)
            
            x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            pred_abcabc = regressor(x_embed, mask)  # (B, 6)
            
            loss = triclinic_loss_fn(pred_abcabc, target_cell, device, target_stats)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_abcabc[:, 0:1].cpu())
            all_pred_b.append(pred_abcabc[:, 1:2].cpu())
            all_pred_c.append(pred_abcabc[:, 2:3].cpu())
            all_pred_alpha.append(pred_abcabc[:, 3:4].cpu())
            all_pred_beta.append(pred_abcabc[:, 4:5].cpu())
            all_pred_gamma.append(pred_abcabc[:, 5:6].cpu())
            all_target_a.append(target_cell[:, 0:1].cpu())
            all_target_b.append(target_cell[:, 1:2].cpu())
            all_target_c.append(target_cell[:, 2:3].cpu())
            all_target_alpha.append(target_cell[:, 3:4].cpu())
            all_target_beta.append(target_cell[:, 4:5].cpu())
            all_target_gamma.append(target_cell[:, 5:6].cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_abcabc, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()
    all_pred_b = torch.cat(all_pred_b).numpy()
    all_pred_c = torch.cat(all_pred_c).numpy()
    all_pred_alpha = torch.cat(all_pred_alpha).numpy()
    all_pred_beta = torch.cat(all_pred_beta).numpy()
    all_pred_gamma = torch.cat(all_pred_gamma).numpy()
    all_target_a = torch.cat(all_target_a).numpy()
    all_target_b = torch.cat(all_target_b).numpy()
    all_target_c = torch.cat(all_target_c).numpy()
    all_target_alpha = torch.cat(all_target_alpha).numpy()
    all_target_beta = torch.cat(all_target_beta).numpy()
    all_target_gamma = torch.cat(all_target_gamma).numpy()
    
    def calc_metrics(pred, target):
        mae = float(np.mean(np.abs(pred - target)))
        rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
        ss_res = np.sum((target - pred) ** 2)
        ss_tot = np.sum((target - np.mean(target)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        return mae, rmse, r2
    
    mae_a, rmse_a, r2_a = calc_metrics(all_pred_a, all_target_a)
    mae_b, rmse_b, r2_b = calc_metrics(all_pred_b, all_target_b)
    mae_c, rmse_c, r2_c = calc_metrics(all_pred_c, all_target_c)
    mae_alpha, rmse_alpha, r2_alpha = calc_metrics(all_pred_alpha, all_target_alpha)
    mae_beta, rmse_beta, r2_beta = calc_metrics(all_pred_beta, all_target_beta)
    mae_gamma, rmse_gamma, r2_gamma = calc_metrics(all_pred_gamma, all_target_gamma)
    
    return avg_loss, mae_a, mae_b, mae_c, mae_alpha, mae_beta, mae_gamma, rmse_a, rmse_b, rmse_c, rmse_alpha, rmse_beta, rmse_gamma, r2_a, r2_b, r2_c, r2_alpha, r2_beta, r2_gamma


def test_regressor(embedding, regressor, dataloader, device, target_stats=None):
    """完整测试，输出所有metrics和R²"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_pred_b = []
    all_pred_c = []
    all_pred_alpha = []
    all_pred_beta = []
    all_pred_gamma = []
    all_target = []
    all_eg_nums = []
    
    with torch.no_grad():
        for batch in dataloader:
            theta_norm = batch['theta_norm'].to(device)
            intensity_norm = batch['intensity_norm'].to(device)
            fwhm_norm = batch['fwhm_norm'].to(device)
            d_squared_norm = batch['d_squared_norm'].to(device)
            mask = batch['mask'].to(device)
            target_cell = batch['cell_params'].to(device)
            eg_idx = batch['eg_idx'].to(device)
            
            batch_size = theta_norm.size(0)
            
            x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            pred_abcabc = regressor(x_embed, mask)  # (B, 6)
            
            loss = triclinic_loss_fn(pred_abcabc, target_cell, device, target_stats)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_abcabc[:, 0:1].cpu())
            all_pred_b.append(pred_abcabc[:, 1:2].cpu())
            all_pred_c.append(pred_abcabc[:, 2:3].cpu())
            all_pred_alpha.append(pred_abcabc[:, 3:4].cpu())
            all_pred_beta.append(pred_abcabc[:, 4:5].cpu())
            all_pred_gamma.append(pred_abcabc[:, 5:6].cpu())
            all_target.append(target_cell.cpu())
            all_eg_nums.append(eg_idx.cpu() + 1)
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_abcabc, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()
    all_pred_b = torch.cat(all_pred_b).numpy()
    all_pred_c = torch.cat(all_pred_c).numpy()
    all_pred_alpha = torch.cat(all_pred_alpha).numpy()
    all_pred_beta = torch.cat(all_pred_beta).numpy()
    all_pred_gamma = torch.cat(all_pred_gamma).numpy()
    all_target = torch.cat(all_target).numpy()
    all_eg_nums = torch.cat(all_eg_nums).numpy()
    
    # 三斜晶系：全部6个参数直接输出
    all_pred_6d = np.zeros((len(all_pred_a), 6))
    all_pred_6d[:, 0] = all_pred_a.squeeze(-1)  # a
    all_pred_6d[:, 1] = all_pred_b.squeeze(-1)  # b
    all_pred_6d[:, 2] = all_pred_c.squeeze(-1)  # c
    all_pred_6d[:, 3] = all_pred_alpha.squeeze(-1)  # alpha
    all_pred_6d[:, 4] = all_pred_beta.squeeze(-1)  # beta
    all_pred_6d[:, 5] = all_pred_gamma.squeeze(-1)  # gamma
    
    # 逐参数指标
    param_names = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    per_param_metrics = {}
    
    for i, name in enumerate(param_names):
        y_true = all_target[:, i]
        y_pred = all_pred_6d[:, i]
        
        mae_val = float(np.mean(np.abs(y_pred - y_true)))
        mse_val = float(np.mean((y_pred - y_true) ** 2))
        rmse_val = float(np.sqrt(mse_val))
        
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2_val = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        mape_val = float(np.mean(np.abs(y_pred - y_true) / (np.abs(y_true) + 1e-6)) * 100)
        
        per_param_metrics[name] = {
            'MAE': mae_val,
            'MSE': mse_val,
            'RMSE': rmse_val,
            'R²': r2_val,
            'MAPE(%)': mape_val
        }
    
    # 晶胞体积误差（三斜晶系体积公式）
    pred_vol = (all_pred_6d[:, 0] * all_pred_6d[:, 1] * all_pred_6d[:, 2] * 
                np.sqrt(1 - np.cos(np.radians(all_pred_6d[:, 3]))**2 - 
                        np.cos(np.radians(all_pred_6d[:, 4]))**2 - 
                        np.cos(np.radians(all_pred_6d[:, 5]))**2 + 
                        2 * np.cos(np.radians(all_pred_6d[:, 3])) * 
                        np.cos(np.radians(all_pred_6d[:, 4])) * 
                        np.cos(np.radians(all_pred_6d[:, 5]))))
    true_vol = (all_target[:, 0] * all_target[:, 1] * all_target[:, 2] * 
                np.sqrt(1 - np.cos(np.radians(all_target[:, 3]))**2 - 
                        np.cos(np.radians(all_target[:, 4]))**2 - 
                        np.cos(np.radians(all_target[:, 5]))**2 + 
                        2 * np.cos(np.radians(all_target[:, 3])) * 
                        np.cos(np.radians(all_target[:, 4])) * 
                        np.cos(np.radians(all_target[:, 5]))))
    vol_errors = np.abs(pred_vol - true_vol)
    mean_vol_error = float(np.mean(vol_errors))
    
    # 每个EG的指标
    eg_metrics = {}
    for eg_num in TRICLINIC_EG_NUMS:
        mask = all_eg_nums == eg_num
        if mask.sum() > 0:
            eg_pred_a = all_pred_a[mask]
            eg_pred_b = all_pred_b[mask]
            eg_pred_c = all_pred_c[mask]
            eg_pred_alpha = all_pred_alpha[mask]
            eg_pred_beta = all_pred_beta[mask]
            eg_pred_gamma = all_pred_gamma[mask]
            eg_target_a = all_target[mask, 0:1]
            eg_target_b = all_target[mask, 1:2]
            eg_target_c = all_target[mask, 2:3]
            eg_target_alpha = all_target[mask, 3:4]
            eg_target_beta = all_target[mask, 4:5]
            eg_target_gamma = all_target[mask, 5:6]
            
            def calc_eg_metrics(pred, target):
                mae = float(np.mean(np.abs(pred - target)))
                rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
                ss_res = np.sum((target - pred) ** 2)
                ss_tot = np.sum((target - np.mean(target)) ** 2)
                r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
                return mae, rmse, r2
            
            eg_mae_a, eg_rmse_a, eg_r2_a = calc_eg_metrics(eg_pred_a, eg_target_a)
            eg_mae_b, eg_rmse_b, eg_r2_b = calc_eg_metrics(eg_pred_b, eg_target_b)
            eg_mae_c, eg_rmse_c, eg_r2_c = calc_eg_metrics(eg_pred_c, eg_target_c)
            eg_mae_alpha, eg_rmse_alpha, eg_r2_alpha = calc_eg_metrics(eg_pred_alpha, eg_target_alpha)
            eg_mae_beta, eg_rmse_beta, eg_r2_beta = calc_eg_metrics(eg_pred_beta, eg_target_beta)
            eg_mae_gamma, eg_rmse_gamma, eg_r2_gamma = calc_eg_metrics(eg_pred_gamma, eg_target_gamma)
            
            eg_metrics[eg_num] = {
                'count': int(mask.sum()),
                'MAE_a': eg_mae_a, 'RMSE_a': eg_rmse_a, 'R²_a': eg_r2_a,
                'MAE_b': eg_mae_b, 'RMSE_b': eg_rmse_b, 'R²_b': eg_r2_b,
                'MAE_c': eg_mae_c, 'RMSE_c': eg_rmse_c, 'R²_c': eg_r2_c,
                'MAE_alpha': eg_mae_alpha, 'RMSE_alpha': eg_rmse_alpha, 'R²_alpha': eg_r2_alpha,
                'MAE_beta': eg_mae_beta, 'RMSE_beta': eg_rmse_beta, 'R²_beta': eg_r2_beta,
                'MAE_gamma': eg_mae_gamma, 'RMSE_gamma': eg_rmse_gamma, 'R²_gamma': eg_r2_gamma
            }
    
    constraint_check = {'no_constraints': True}
    
    results = {
        'avg_loss': avg_loss,
        'num_samples': num_samples,
        'per_param_metrics': per_param_metrics,
        'mean_volume_error': mean_vol_error,
        'volume_errors': vol_errors,
        'eg_metrics': eg_metrics,
        'constraint_check': constraint_check,
        'all_pred_a': all_pred_a, 'all_pred_b': all_pred_b, 'all_pred_c': all_pred_c,
        'all_pred_alpha': all_pred_alpha, 'all_pred_beta': all_pred_beta, 'all_pred_gamma': all_pred_gamma,
        'all_pred_6d': all_pred_6d, 'all_target': all_target,
    }
    
    return results


def generate_test_report(results):
    """生成测试报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("TRICLINIC REGRESSOR TEST REPORT (Phase 5)")
    lines.append("No symmetry constraints: model outputs all 6 parameters (a, b, c, α, β, γ)")
    lines.append("=" * 60)
    lines.append(f"Test samples: {results['num_samples']}")
    lines.append(f"Average loss: {results['avg_loss']:.4f}")
    lines.append("")
    
    lines.append("Symmetry Constraint Check:")
    lines.append("  No symmetry constraints (triclinic system)")
    lines.append("")
    
    lines.append("Per-Parameter Metrics:")
    lines.append("-" * 60)
    lines.append(f"{'Param':<8} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'MAPE(%)':>10}")
    lines.append("-" * 60)
    for name in ['a', 'b', 'c', 'alpha', 'beta', 'gamma']:
        m = results['per_param_metrics'][name]
        lines.append(f"{name:<8} {m['MAE']:>10.4f} {m['RMSE']:>10.4f} {m['R²']:>10.4f} {m['MAPE(%)']:>10.2f}")
    lines.append("-" * 60)
    lines.append("")
    
    lines.append(f"Mean Volume Error: {results['mean_volume_error']:.2f} A³")
    lines.append("")
    
    lines.append("Per-EG Metrics (all 6 parameters):")
    lines.append("-" * 150)
    lines.append(f"{'EG':<6} {'Count':>6} {'MAE(a)':>10} {'RMSE(a)':>10} {'R²(a)':>10} {'MAE(b)':>10} {'RMSE(b)':>10} {'R²(b)':>10} {'MAE(c)':>10} {'RMSE(c)':>10} {'R²(c)':>10} {'MAE(α)':>10} {'RMSE(α)':>10} {'R²(α)':>10} {'MAE(β)':>10} {'RMSE(β)':>10} {'R²(β)':>10} {'MAE(γ)':>10} {'RMSE(γ)':>10} {'R²(γ)':>10}")
    lines.append("-" * 150)
    for eg_num in TRICLINIC_EG_NUMS:
        if eg_num in results['eg_metrics']:
            m = results['eg_metrics'][eg_num]
            lines.append(f"EG{eg_num:<4} {m['count']:>6} {m['MAE_a']:>10.4f} {m['RMSE_a']:>10.4f} {m['R²_a']:>10.4f} {m['MAE_b']:>10.4f} {m['RMSE_b']:>10.4f} {m['R²_b']:>10.4f} {m['MAE_c']:>10.4f} {m['RMSE_c']:>10.4f} {m['R²_c']:>10.4f} {m['MAE_alpha']:>10.4f} {m['RMSE_alpha']:>10.4f} {m['R²_alpha']:>10.4f} {m['MAE_beta']:>10.4f} {m['RMSE_beta']:>10.4f} {m['R²_beta']:>10.4f} {m['MAE_gamma']:>10.4f} {m['RMSE_gamma']:>10.4f} {m['R²_gamma']:>10.4f}")
    lines.append("-" * 150)
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def main():
    # ========== 显存优化设置 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    parser = argparse.ArgumentParser(description='Triclinic Regressor Training - Phase 5')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_triclinic', help='Checkpoint directory')
    parser.add_argument('--num_samples', type=int, default=None, help='Max total samples to load')
    parser.add_argument('--max_epochs', type=int, default=1000, help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate (regressor uses this, embedding uses 0.5x)')
    parser.add_argument('--angle_lr_multiplier', type=float, default=3.0, help='Angle head (α,β,γ) learning rate multiplier (default: 3.0, since angle std is large and gradients are small)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=10.0, help='Max gradient norm for clipping')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (affects sampling, split, sampler)')
    parser.add_argument('--warmup_epochs', type=int, default=3, help='Warmup epochs (linear warmup from 0 to base_lr)')
    parser.add_argument('--freeze_angle_epochs', type=int, default=50, help='Two-stage training: freeze angle_head for first N epochs (default: 50). Set to 0 to disable.')
    parser.add_argument('--stage2_lr_multiplier', type=float, default=0.1, help='Stage 2: multiply non-angle lr by this factor (default: 0.1) to let angle catch up on fixed a/b/c')
    parser.add_argument('--restart_T0', type=int, default=400, help='CosineAnnealingWarmRestarts: first restart period (epochs)')
    parser.add_argument('--restart_Tmult', type=int, default=2, help='CosineAnnealingWarmRestarts: T_i multiplier after each restart')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test ratio')
    parser.add_argument('--auto_resume', action='store_true', help='Auto resume from checkpoint')
    parser.add_argument('--no_resume', action='store_true', help='Do not resume training')
    parser.add_argument('--early_stop_patience', type=int, default=30, help='Early stop patience')
    parser.add_argument('--no_early_stop', action='store_true', help='Disable early stopping')
    parser.add_argument('--min_lr', type=float, default=5e-6, help='Minimum learning rate (floor for scheduler). Default: 5e-6')
    args = parser.parse_args()
    
    # Configuration
    dataset_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv'
    batch_size = args.batch_size
    max_epochs = args.max_epochs
    learning_rate = args.lr
    weight_decay = args.weight_decay
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    early_stop_patience = args.early_stop_patience
    early_stop_min_delta = 0.001
    use_early_stop = not args.no_early_stop

    # 全局随机种子（确保可复现）
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Random seed: {seed} (for reproducibility)")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Phase 5: Triclinic Regressor Only Training")
    print(f"Triclinic EG numbers: {TRICLINIC_EG_NUMS}")
    print(f"Number of triclinic EGs: {len(TRICLINIC_EG_NUMS)}")
    print("No symmetry constraints: all 6 parameters optimized (a, b, c, α, β, γ)")
    print("Model output: 6D (all parameters)")
    print(f"Early stopping: {'DISABLED' if not use_early_stop else f'enabled (starts after epoch 200, patience={early_stop_patience}, min_delta={early_stop_min_delta})'}")
    
    # ========== 加载数据集并筛选triclinic样本 ==========
    print("\nLoading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=20)
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # 筛选triclinic样本
    print("Filtering triclinic samples...")
    triclinic_indices = filter_triclinic_samples(full_dataset)
    print(f"Triclinic samples found: {len(triclinic_indices)}")
    
    if len(triclinic_indices) == 0:
        print("ERROR: No triclinic samples found in dataset!")
        return
    
    # 限制样本数（随机采样）
    if args.num_samples is not None and args.num_samples < len(triclinic_indices):
        rng = np.random.RandomState(seed)
        triclinic_indices = list(rng.choice(triclinic_indices, size=args.num_samples, replace=False))
        print(f"Randomly sampled {args.num_samples} triclinic samples")
    
    # 创建triclinic子集
    triclinic_dataset = Subset(full_dataset, triclinic_indices)
    actual_samples = len(triclinic_dataset)
    print(f"Actual triclinic samples used: {actual_samples}")
    
    # 按EG划分数据集（确保每个EG都有训练/验证/测试样本）
    print("\nSplitting dataset by EG...")
    eg_to_indices = {}
    for idx in triclinic_indices:
        eg_label = full_dataset.dataset_df.iloc[idx]['eg_id']
        eg_num = int(eg_label.replace('EG', ''))
        eg_idx_in_dataset = full_dataset.eg_to_idx[eg_label]
        if eg_idx_in_dataset not in eg_to_indices:
            eg_to_indices[eg_idx_in_dataset] = []
        eg_to_indices[eg_idx_in_dataset].append(idx)
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    for eg_idx in sorted(eg_to_indices.keys()):
        indices = eg_to_indices[eg_idx]
        n = len(indices)
        test_size_eg = int(n * test_ratio)
        val_size_eg = int(n * val_ratio)
        train_size_eg = n - val_size_eg - test_size_eg
        
        perm = np.random.RandomState(seed + eg_idx).permutation(n)
        train_indices.extend([indices[i] for i in perm[:train_size_eg]])
        val_indices.extend([indices[i] for i in perm[train_size_eg:train_size_eg + val_size_eg]])
        test_indices.extend([indices[i] for i in perm[train_size_eg + val_size_eg:]])
    
    print(f"Train: {len(train_indices)} | Val: {len(val_indices)} | Test: {len(test_indices)}")
    
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    # 使用EG分层采样器，确保每个batch都有代表性
    train_sampler = EGStratifiedSampler(train_dataset, batch_size=batch_size, shuffle=True, seed=seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn)
    
    # ========== 计算目标值统计量（用于归一化） ==========
    print("\nComputing target statistics for normalization...")
    all_targets = []
    for idx in train_indices:
        sample = full_dataset[idx]
        cell = sample['cell_params']
        all_targets.append(torch.tensor([cell[0], cell[1], cell[2], cell[3], cell[4], cell[5]]))  # a, b, c, α, β, γ
    all_targets = torch.stack(all_targets)  # (N, 6)
    
    target_stats = {
        'mean': all_targets.mean(dim=0).to(device),  # (6,)
        'std': all_targets.std(dim=0).to(device)     # (6,)
    }
    # 防止std为0导致除零
    for k in ['std']:
        target_stats[k] = torch.clamp(target_stats[k], min=1e-8)
    print(f"Target statistics (train set):")
    print(f"  a: mean={target_stats['mean'][0]:.4f}, std={target_stats['std'][0]:.4f}")
    print(f"  b: mean={target_stats['mean'][1]:.4f}, std={target_stats['std'][1]:.4f}")
    print(f"  c: mean={target_stats['mean'][2]:.4f}, std={target_stats['std'][2]:.4f}")
    print(f"  α: mean={target_stats['mean'][3]:.4f}, std={target_stats['std'][3]:.4f}")
    print(f"  β: mean={target_stats['mean'][4]:.4f}, std={target_stats['std'][4]:.4f}")
    print(f"  γ: mean={target_stats['mean'][5]:.4f}, std={target_stats['std'][5]:.4f}")
    
    # ========== 创建模型 ==========
    print("\nCreating models...")
    
    # 特征值嵌入（与回归器同时训练）
    embedding = MultiFeatureEmbedding(d_model=256, max_peaks=20, dropout=0.1)
    
    # 加载预训练 embedding 参数（来自分类器最佳模型）
    embedding_weights_path = 'models/embedding_params.pth'
    if os.path.exists(embedding_weights_path):
        print(f"Loading pre-trained embedding from: {embedding_weights_path}")
        pretrained_embedding = torch.load(embedding_weights_path, map_location='cpu')
        missing, unexpected = embedding.load_state_dict(pretrained_embedding, strict=True)
        if not missing and not unexpected:
            print("  Pre-trained embedding loaded successfully ✓")
        else:
            if missing:
                print(f"  WARNING - Missing keys: {missing}")
            if unexpected:
                print(f"  WARNING - Unexpected keys: {unexpected}")
    else:
        print(f"WARNING: Pre-trained embedding not found at {embedding_weights_path}")
        print("  Using randomly initialized embedding")
    
    embedding.to(device)
    embedding_params = sum(p.numel() for p in embedding.parameters() if p.requires_grad)
    print(f"Embedding parameters (trainable): {embedding_params:,}")
    
    # 三斜晶系回归器（CNN+Transformer，无约束：输出6维参数a, b, c, α, β, γ）
    regressor = TriclinicRegressor(d_model=256, dropout=0.1)
    regressor.to(device)
    trainable_params = sum(p.numel() for p in regressor.parameters() if p.requires_grad)
    print(f"Triclinic regressor parameters (trainable): {trainable_params:,}")
    print(f"  Output dimension: {regressor.num_optimizable} (all 6 parameters: a, b, c, α, β, γ)")
    print(f"  No symmetry constraints")
    
    # 优化器（同时优化embedding和regressor）
    # 参数分组：角度头(α,β,γ)使用更高学习率（std大、梯度小）
    angle_lr_mult = args.angle_lr_multiplier
    angle_lr = learning_rate * angle_lr_mult
    optimizer = optim.AdamW([
        {'params': embedding.parameters(),         'lr': learning_rate * 0.3},  # embedding 0.3x
        {'params': regressor.cnn.parameters(),     'lr': learning_rate},
        {'params': regressor.transformer.parameters(), 'lr': learning_rate},
        {'params': regressor.reg_trunk.parameters(),   'lr': learning_rate},
        {'params': regressor.length_head.parameters(), 'lr': learning_rate},
        {'params': regressor.angle_head.parameters(),  'lr': angle_lr},         # 角度头 ×3
    ], weight_decay=weight_decay)
    print(f"  Angle head lr multiplier: ×{angle_lr_mult:.1f}  (angle_head lr = {angle_lr:.6f})")
    
    # 学习率调度器：Warmup + CosineAnnealingWarmRestarts
    warmup_epochs = args.warmup_epochs
    freeze_angle_epochs = args.freeze_angle_epochs    # 两阶段训练: 前 N 轮冻结角度头
    stage2_lr_mult = args.stage2_lr_multiplier          # 阶段2非角度lr乘数
    restart_T0 = args.restart_T0          # 首次重启周期
    restart_Tmult = args.restart_Tmult     # 周期递增倍数
    min_lr = args.min_lr
    min_lambda = min_lr / learning_rate    # LambdaLR 的最小 lambda 值

    def lr_lambda(epoch):
        """Warmup(线性) + CosineAnnealingWarmRestarts（带 min_lr 下限）"""
        if epoch < warmup_epochs:
            # 线性 warmup: 0 → 1
            return (epoch + 1) / warmup_epochs
        else:
            # Warmup 之后：CosineAnnealingWarmRestarts
            t = epoch - warmup_epochs
            # 计算当前处于第几个重启周期
            # T_i = T_0 * T_mult^i，找到 i 使得 sum(T_j for j<=i) > t
            i = 0
            T_i = restart_T0
            while t >= T_i and T_i > 0:
                t -= T_i
                i += 1
                T_i = restart_T0 * (restart_Tmult ** i)
            # 当前周期内的余弦衰减，下限为 min_lambda
            cosine_val = (1 + math.cos(math.pi * t / max(T_i, 1))) / 2
            return max(cosine_val, min_lambda)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    print(f"Scheduler: Warmup({warmup_epochs}) + CosineWarmRestarts(T_0={restart_T0}, T_mult={restart_Tmult}, min_lr={min_lr})")
    
    # ========== 恢复检查点 ==========
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume:
        checkpoint = load_checkpoint(args.resume, embedding, regressor, optimizer, scheduler)
        if checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
    elif os.path.exists(os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')) and not args.no_resume:
        if args.auto_resume:
            checkpoint_path = os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')
            checkpoint = load_checkpoint(checkpoint_path, embedding, regressor, optimizer, scheduler)
            if checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                best_val_loss = checkpoint['best_val_loss']
        else:
            print("Found existing checkpoint. Use --auto_resume to resume or --no_resume to skip")
    
    # ========== 训练循环 ==========
    print(f"\nStarting triclinic regressor training ({max_epochs} epochs)...")
    
    # 两阶段训练: 阶段1冻结角度头
    if freeze_angle_epochs > 0:
        for p in regressor.angle_head.parameters():
            p.requires_grad = False
        print(f"  [Stage 1] Freezing angle_head for first {freeze_angle_epochs} epochs (requires_grad=False)")
        print(f"           angle_head params: {sum(p.numel() for p in regressor.angle_head.parameters()):,}")
        # 若从 checkpoint 恢复且已过冻结阶段, 直接进入阶段2
        # 注意: scheduler.load_state_dict 已恢复 stage 2 切换后的 base_lrs (已被 ×stage2_lr_mult),
        #       这里只需恢复 requires_grad=True, 不能再次修改 base_lrs (会造成重复衰减)
        if start_epoch >= freeze_angle_epochs:
            for p in regressor.angle_head.parameters():
                p.requires_grad = True
            print(f"  [Stage 2] Resuming at epoch {start_epoch+1} (past freeze stage), angle_head unfrozen")
            print(f"           base_lrs already restored from checkpoint: {[f'{lr:.2e}' for lr in scheduler.base_lrs]}")
    
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = TriclinicTrainingHistory()
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            # 两阶段训练: 阶段切换
            if freeze_angle_epochs > 0 and epoch == freeze_angle_epochs:
                # 解冻角度头
                for p in regressor.angle_head.parameters():
                    p.requires_grad = True
                # 阶段2: 降低非角度参数lr, 让角度在已固定的a/b/c基础上学习
                # 修改 scheduler.base_lrs (LambdaLR 用 base_lrs * lambda(epoch) 计算 lr)
                # 参数组顺序: [embedding, cnn, transformer, reg_trunk, length_head, angle_head]
                # 非角度组: 0-4, 角度组: 5
                for i in range(5):  # 0,1,2,3,4 = embedding, cnn, transformer, reg_trunk, length_head
                    scheduler.base_lrs[i] *= stage2_lr_mult
                print(f"\n  [Stage 2] Epoch {epoch+1}: Unfreezing angle_head")
                print(f"           Non-angle lr x{stage2_lr_mult} (base_lrs: {[f'{lr:.6f}' for lr in scheduler.base_lrs]})")
                print(f"           Angle head lr unchanged (x{angle_lr_mult:.1f})")
            
            # 判断当前是否在冻结阶段
            is_freeze_stage = (freeze_angle_epochs > 0 and epoch < freeze_angle_epochs)
            
            # 两阶段训练: 阶段1 volume_loss_weight=0 (角度冻结时体积因子≈0, 噪声梯度)
            #            阶段2 volume_loss_weight=0.05 (角度解冻后启用物理约束)
            vol_w = 0.0 if is_freeze_stage else 0.05
            train_loss, embed_grad_norm, regr_grad_norm = train_epoch(embedding, regressor, train_loader, device, optimizer, args.max_grad_norm, target_stats, freeze_angle=is_freeze_stage, volume_loss_weight=vol_w)
            val_loss, val_mae_a, val_mae_b, val_mae_c, val_mae_alpha, val_mae_beta, val_mae_gamma, val_rmse_a, val_rmse_b, val_rmse_c, val_rmse_alpha, val_rmse_beta, val_rmse_gamma, val_r2_a, val_r2_b, val_r2_c, val_r2_alpha, val_r2_beta, val_r2_gamma = eval_epoch(embedding, regressor, val_loader, device, target_stats)
            
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            scheduler.step()
            all_lrs = scheduler.get_last_lr()       # [emb_lr, reg_lr]
            current_lr = all_lrs[1]                  # 用 regressor LR 作为代表值存入 history
            
            epoch_time = time.time() - epoch_start_time
            
            history.append(train_loss, val_loss, val_mae_a, val_mae_b, val_mae_c, val_mae_alpha, val_mae_beta, val_mae_gamma,
                          val_rmse_a, val_rmse_b, val_rmse_c, val_rmse_alpha, val_rmse_beta, val_rmse_gamma,
                          val_r2_a, val_r2_b, val_r2_c, val_r2_alpha, val_r2_beta, val_r2_gamma, current_lr, epoch_time)
            
            if (epoch + 1) % 10 == 0 or epoch == start_epoch:
                stage_tag = f" [Stage {'1 (frozen)' if is_freeze_stage else '2 (angle)'}]" if freeze_angle_epochs > 0 else ""
                print(f"\nEpoch {epoch+1}/{max_epochs}{stage_tag}")
                print(f"Time: {epoch_time:.2f}s | LR: {current_lr:.6f}")
                print(f"Train Loss: {train_loss:.4f} | Embed Grad: {embed_grad_norm:.4f} | Regr Grad: {regr_grad_norm:.4f}")
                print(f"Val Loss: {val_loss:.4f} | MAE(a): {val_mae_a:.4f} | MAE(b): {val_mae_b:.4f} | MAE(c): {val_mae_c:.4f}")
                print(f"MAE(α): {val_mae_alpha:.4f} | MAE(β): {val_mae_beta:.4f} | MAE(γ): {val_mae_gamma:.4f}")
                print(f"R²(a): {val_r2_a:.4f} | R²(b): {val_r2_b:.4f} | R²(c): {val_r2_c:.4f}")
                print(f"R²(α): {val_r2_alpha:.4f} | R²(β): {val_r2_beta:.4f} | R²(γ): {val_r2_gamma:.4f}")
            
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                os.makedirs('models_triclinic', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_triclinic/best_triclinic_regressor.pth')
                epochs_without_improvement = 0
                if (epoch + 1) % 10 == 0 or epoch == start_epoch:
                    print("Saved best model to models_triclinic/best_triclinic_regressor.pth")
            else:
                # 200轮之后才开始累计早停计数
                if (epoch + 1) >= 200:
                    epochs_without_improvement += 1
            
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            
            # 200轮之后才启动早停机制
            if not args.no_early_stop and (epoch + 1) >= 200 and epochs_without_improvement >= early_stop_patience:
                print(f"\nEarly stopping: {early_stop_patience} epochs without improvement")
                print(f"Best val loss: {best_val_loss:.4f}")
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
                os.makedirs('models_triclinic', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_triclinic/best_triclinic_regressor_final.pth')
                print("Saved final model weights")
                break
        else:
            save_checkpoint(max_epochs - 1, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            os.makedirs('models_triclinic', exist_ok=True)
            torch.save({
                'embedding_state_dict': embedding.state_dict(),
                'regressor_state_dict': regressor.state_dict(),
            }, 'models_triclinic/best_triclinic_regressor_final.pth')
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history.save_to_json(os.path.join('./reports_triclinic', f'training_history_interrupted_{timestamp}.json'))
        history.plot_losses('./reports_triclinic')
        print("Checkpoint and history saved. Training paused.")
        return
    
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
        raise
    
    total_time = time.time() - training_start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    
    print(f"\nTriclinic regressor training complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history.save_to_json(os.path.join('./reports_triclinic', f'training_history_{timestamp}.json'))
    history.plot_losses('./reports_triclinic')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting triclinic regressor test evaluation...")
    print("=" * 60)
    
    print("Loading best model weights...")
    checkpoint = torch.load('models_triclinic/best_triclinic_regressor.pth', map_location=device)
    embedding.load_state_dict(checkpoint['embedding_state_dict'])
    regressor.load_state_dict(checkpoint['regressor_state_dict'])
    
    test_results = test_regressor(embedding, regressor, test_loader, device, target_stats)
    test_report = generate_test_report(test_results)
    print(test_report)
    
    os.makedirs('reports_triclinic', exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join('reports_triclinic', f'test_triclinic_report_{timestamp}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(test_report)
    print(f"\nTest report saved to: {report_path}")
    
    # 保存预测值散点图（a, b, c, α, β, γ）
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    axes[0, 0].scatter(test_results['all_target'][:, 0], test_results['all_pred_a'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 0].min(), test_results['all_pred_a'].min())
    max_val = max(test_results['all_target'][:, 0].max(), test_results['all_pred_a'].max())
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[0, 0].set_xlabel('True a (Angstrom)', fontsize=12)
    axes[0, 0].set_ylabel('Predicted a (Angstrom)', fontsize=12)
    axes[0, 0].set_title(f'Parameter a (R²={test_results["per_param_metrics"]["a"]["R²"]:.4f})', fontsize=13)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(test_results['all_target'][:, 1], test_results['all_pred_b'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 1].min(), test_results['all_pred_b'].min())
    max_val = max(test_results['all_target'][:, 1].max(), test_results['all_pred_b'].max())
    axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[0, 1].set_xlabel('True b (Angstrom)', fontsize=12)
    axes[0, 1].set_ylabel('Predicted b (Angstrom)', fontsize=12)
    axes[0, 1].set_title(f'Parameter b (R²={test_results["per_param_metrics"]["b"]["R²"]:.4f})', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[0, 2].scatter(test_results['all_target'][:, 2], test_results['all_pred_c'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 2].min(), test_results['all_pred_c'].min())
    max_val = max(test_results['all_target'][:, 2].max(), test_results['all_pred_c'].max())
    axes[0, 2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[0, 2].set_xlabel('True c (Angstrom)', fontsize=12)
    axes[0, 2].set_ylabel('Predicted c (Angstrom)', fontsize=12)
    axes[0, 2].set_title(f'Parameter c (R²={test_results["per_param_metrics"]["c"]["R²"]:.4f})', fontsize=13)
    axes[0, 2].grid(True, alpha=0.3)
    
    axes[1, 0].scatter(test_results['all_target'][:, 3], test_results['all_pred_alpha'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 3].min(), test_results['all_pred_alpha'].min())
    max_val = max(test_results['all_target'][:, 3].max(), test_results['all_pred_alpha'].max())
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[1, 0].set_xlabel('True α (degree)', fontsize=12)
    axes[1, 0].set_ylabel('Predicted α (degree)', fontsize=12)
    axes[1, 0].set_title(f'Angle α (R²={test_results["per_param_metrics"]["alpha"]["R²"]:.4f})', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].scatter(test_results['all_target'][:, 4], test_results['all_pred_beta'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 4].min(), test_results['all_pred_beta'].min())
    max_val = max(test_results['all_target'][:, 4].max(), test_results['all_pred_beta'].max())
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[1, 1].set_xlabel('True β (degree)', fontsize=12)
    axes[1, 1].set_ylabel('Predicted β (degree)', fontsize=12)
    axes[1, 1].set_title(f'Angle β (R²={test_results["per_param_metrics"]["beta"]["R²"]:.4f})', fontsize=13)
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].scatter(test_results['all_target'][:, 5], test_results['all_pred_gamma'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 5].min(), test_results['all_pred_gamma'].min())
    max_val = max(test_results['all_target'][:, 5].max(), test_results['all_pred_gamma'].max())
    axes[1, 2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[1, 2].set_xlabel('True γ (degree)', fontsize=12)
    axes[1, 2].set_ylabel('Predicted γ (degree)', fontsize=12)
    axes[1, 2].set_title(f'Angle γ (R²={test_results["per_param_metrics"]["gamma"]["R²"]:.4f})', fontsize=13)
    axes[1, 2].grid(True, alpha=0.3)
    
    fig.suptitle('Triclinic Regressor: Predicted vs True', fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join('reports_triclinic', f'pred_vs_true_{time.strftime("%Y%m%d_%H%M%S")}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Prediction scatter plot saved to: reports_triclinic/pred_vs_true_{time.strftime('%Y%m%d_%H%M%S')}.png")
    
    print("\nPhase 5 triclinic regressor training complete!")


if __name__ == '__main__':
    main()
