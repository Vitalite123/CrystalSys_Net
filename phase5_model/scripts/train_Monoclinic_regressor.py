"""
单斜晶系回归器独立训练脚本 - Phase 5
仅训练monoclinic晶系的CNN+Transformer回归器

对称性硬约束在模型建立时固化：
- 单斜晶系只优化参数 a, b, c, β
- 回归头输出维度 = 4
- 数据在任何时候都不展开为6维
- 训练/验证/测试全程使用4维输出

Embedding与Regressor联合训练：
- Embedding学习率 = regressor学习率 × 0.3
- 同时优化特征嵌入和晶胞参数回归
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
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
from src.monoclinic_regressor import MonoclinicRegressor, count_parameters
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 单斜晶系对应的EG编号 (1-101)
MONOCLINIC_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'monoclinic']
MONOCLINIC_EG_INDICES = [eg - 1 for eg in MONOCLINIC_EG_NUMS]  # 0-100 索引


class MonoclinicTrainingHistory:
    """单斜晶系回归器训练历史"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae_a': [],
            'val_mae_b': [],
            'val_mae_c': [],
            'val_mae_beta': [],
            'val_rmse_a': [],
            'val_rmse_b': [],
            'val_rmse_c': [],
            'val_rmse_beta': [],
            'val_r2_a': [],
            'val_r2_b': [],
            'val_r2_c': [],
            'val_r2_beta': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, val_loss, val_mae_a, val_mae_b, val_mae_c, val_mae_beta,
               val_rmse_a, val_rmse_b, val_rmse_c, val_rmse_beta,
               val_r2_a, val_r2_b, val_r2_c, val_r2_beta, lr, epoch_time):
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['val_mae_a'].append(float(val_mae_a))
        self.history['val_mae_b'].append(float(val_mae_b))
        self.history['val_mae_c'].append(float(val_mae_c))
        self.history['val_mae_beta'].append(float(val_mae_beta))
        self.history['val_rmse_a'].append(float(val_rmse_a))
        self.history['val_rmse_b'].append(float(val_rmse_b))
        self.history['val_rmse_c'].append(float(val_rmse_c))
        self.history['val_rmse_beta'].append(float(val_rmse_beta))
        self.history['val_r2_a'].append(float(val_r2_a))
        self.history['val_r2_b'].append(float(val_r2_b))
        self.history['val_r2_c'].append(float(val_r2_c))
        self.history['val_r2_beta'].append(float(val_r2_beta))
        self.history['learning_rate'].append(float(lr))
        self.history['epoch_time'].append(float(epoch_time))
    
    def save_to_json(self, filepath):
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports_monoclinic'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Monoclinic Regressor Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'monoclinic_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # MAE / RMSE 曲线 (a)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Error (Angstrom)', fontsize=12)
        ax2.set_title('Monoclinic Regressor - Parameter a', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'monoclinic_mae_rmse_a.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # MAE / RMSE 曲线 (b)
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['val_mae_b'], 'g-', label='MAE(b)', linewidth=1.5)
        ax3.plot(epochs, self.history['val_rmse_b'], 'orange', label='RMSE(b)', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Error (Angstrom)', fontsize=12)
        ax3.set_title('Monoclinic Regressor - Parameter b', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'monoclinic_mae_rmse_b.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        # MAE / RMSE 曲线 (c)
        fig4, ax4 = plt.subplots(figsize=(10, 6))
        ax4.plot(epochs, self.history['val_mae_c'], 'g-', label='MAE(c)', linewidth=1.5)
        ax4.plot(epochs, self.history['val_rmse_c'], 'orange', label='RMSE(c)', linewidth=1.5)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Error (Angstrom)', fontsize=12)
        ax4.set_title('Monoclinic Regressor - Parameter c', fontsize=14)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        fig4.savefig(os.path.join(output_dir, 'monoclinic_mae_rmse_c.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        # MAE / RMSE 曲线 (β)
        fig5, ax5 = plt.subplots(figsize=(10, 6))
        ax5.plot(epochs, self.history['val_mae_beta'], 'g-', label='MAE(β)', linewidth=1.5)
        ax5.plot(epochs, self.history['val_rmse_beta'], 'orange', label='RMSE(β)', linewidth=1.5)
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('Error (degree)', fontsize=12)
        ax5.set_title('Monoclinic Regressor - Angle β', fontsize=14)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        fig5.savefig(os.path.join(output_dir, 'monoclinic_mae_rmse_beta.png'), dpi=150, bbox_inches='tight')
        plt.close(fig5)
        
        # R² 曲线
        fig6, ax6 = plt.subplots(figsize=(10, 6))
        ax6.plot(epochs, self.history['val_r2_a'], 'b-', label='R²(a)', linewidth=1.5)
        ax6.plot(epochs, self.history['val_r2_b'], 'r-', label='R²(b)', linewidth=1.5)
        ax6.plot(epochs, self.history['val_r2_c'], 'g-', label='R²(c)', linewidth=1.5)
        ax6.plot(epochs, self.history['val_r2_beta'], 'orange', label='R²(β)', linewidth=1.5)
        ax6.set_xlabel('Epoch', fontsize=12)
        ax6.set_ylabel('R²', fontsize=12)
        ax6.set_title('Monoclinic Regressor - R²', fontsize=14)
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        fig6.savefig(os.path.join(output_dir, 'monoclinic_r2.png'), dpi=150, bbox_inches='tight')
        plt.close(fig6)
        
        # 汇总图
        fig7, axes = plt.subplots(2, 3, figsize=(18, 10))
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
        
        axes[1, 1].plot(epochs, self.history['val_mae_beta'], 'g-', label='MAE(β)', linewidth=1.5)
        axes[1, 1].plot(epochs, self.history['val_rmse_beta'], 'orange', label='RMSE(β)', linewidth=1.5)
        axes[1, 1].set_title('Angle β Error', fontsize=12)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[1, 2].plot(epochs, self.history['val_r2_a'], 'b-', label='R²(a)', linewidth=1.5)
        axes[1, 2].plot(epochs, self.history['val_r2_b'], 'r-', label='R²(b)', linewidth=1.5)
        axes[1, 2].plot(epochs, self.history['val_r2_c'], 'g-', label='R²(c)', linewidth=1.5)
        axes[1, 2].plot(epochs, self.history['val_r2_beta'], 'orange', label='R²(β)', linewidth=1.5)
        axes[1, 2].set_title('R²', fontsize=12)
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        fig7.suptitle('Monoclinic Regressor Training Summary', fontsize=14)
        plt.tight_layout()
        fig7.savefig(os.path.join(output_dir, 'monoclinic_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig7)
        
        print(f"Monoclinic regressor plots saved to: {output_dir}")


def filter_monoclinic_samples(dataset):
    """从数据集中筛选monoclinic晶系样本（pandas向量化过滤，避免逐个加载样本）"""
    monoclinic_eg_nums = set()
    for eg_num in range(1, 102):
        if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'monoclinic':
            monoclinic_eg_nums.add(eg_num)
    
    df = dataset.dataset_df
    # 提取EG编号数字
    eg_nums = df['eg_id'].apply(lambda x: int(x.replace('EG', '')))
    # 向量化筛选
    monoclinic_indices = eg_nums[eg_nums.isin(monoclinic_eg_nums)].index.tolist()
    return monoclinic_indices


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


def save_checkpoint(epoch, embedding, model, optimizer, scheduler, best_val_loss, checkpoint_dir='checkpoints_monoclinic'):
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


def monoclinic_loss_fn(pred_abcbeta, target_cell, device, target_stats=None, high_value_weight_power=0.0):
    """
    单斜晶系专属损失函数
    目标值归一化：pred 和 target 都转换到标准化空间 (target - mean) / std
    解决"预测均值即最优"的局部最优陷阱

    Args:
        pred_abcbeta: (B, 4) - 预测的参数 [a, b, c, β]（原始尺度）
        target_cell: (B, 6) - 真实晶胞参数 [a, b, c, alpha, beta, gamma]（原始尺度）
        device: 计算设备
        target_stats: dict - {'mean': [mean_a, mean_b, mean_c, mean_beta], 'std': [std_a, std_b, std_c, std_beta]}
        high_value_weight_power: float - 高值样本权重指数（0=禁用，>0=启用，值越大高值权重越高）
    """
    target_a = target_cell[:, 0:1]  # (B, 1)
    target_b = target_cell[:, 1:2]  # (B, 1)
    target_c = target_cell[:, 2:3]  # (B, 1)
    target_beta = target_cell[:, 4:5]  # (B, 1)

    pred_a = pred_abcbeta[:, 0:1]  # (B, 1)
    pred_b = pred_abcbeta[:, 1:2]  # (B, 1)
    pred_c = pred_abcbeta[:, 2:3]  # (B, 1)
    pred_beta = pred_abcbeta[:, 3:4]  # (B, 1)

    # ========== 目标值归一化 ==========
    if target_stats is not None:
        mean_a, mean_b, mean_c, mean_beta = target_stats['mean']
        std_a, std_b, std_c, std_beta = target_stats['std']
        # 标准化到零均值单位方差空间
        norm_pred_a = (pred_a - mean_a) / std_a
        norm_target_a = (target_a - mean_a) / std_a
        norm_pred_b = (pred_b - mean_b) / std_b
        norm_target_b = (target_b - mean_b) / std_b
        norm_pred_c = (pred_c - mean_c) / std_c
        norm_target_c = (target_c - mean_c) / std_c
        norm_pred_beta = (pred_beta - mean_beta) / std_beta
        norm_target_beta = (target_beta - mean_beta) / std_beta
    else:
        # 无统计量时退化为原始值
        norm_pred_a, norm_target_a = pred_a, target_a
        norm_pred_b, norm_target_b = pred_b, target_b
        norm_pred_c, norm_target_c = pred_c, target_c
        norm_pred_beta, norm_target_beta = pred_beta, target_beta

    # ========== 高值样本权重 ==========
    if high_value_weight_power > 0.0:
        # 基于原始目标值计算权重：weight = (target / mean)^power
        weight_a = (target_a / (mean_a + 1e-8)) ** high_value_weight_power
        weight_b = (target_b / (mean_b + 1e-8)) ** high_value_weight_power
        weight_c = (target_c / (mean_c + 1e-8)) ** high_value_weight_power
        weight_beta = (target_beta / (mean_beta + 1e-8)) ** high_value_weight_power
        # 综合权重（取最大值或平均值）
        sample_weight = (weight_a + weight_b + weight_c + weight_beta) / 4.0
        # 归一化权重，使总损失尺度不变
        sample_weight = sample_weight / (sample_weight.mean() + 1e-8)
    else:
        sample_weight = None

    # ========== 1. MAE损失（标准化空间） ==========
    if sample_weight is not None:
        mae_a = torch.mean(torch.abs(norm_pred_a - norm_target_a) * sample_weight)
        mae_b = torch.mean(torch.abs(norm_pred_b - norm_target_b) * sample_weight)
        mae_c = torch.mean(torch.abs(norm_pred_c - norm_target_c) * sample_weight)
        mae_beta = torch.mean(torch.abs(norm_pred_beta - norm_target_beta) * sample_weight)
    else:
        mae_a = torch.mean(torch.abs(norm_pred_a - norm_target_a))
        mae_b = torch.mean(torch.abs(norm_pred_b - norm_target_b))
        mae_c = torch.mean(torch.abs(norm_pred_c - norm_target_c))
        mae_beta = torch.mean(torch.abs(norm_pred_beta - norm_target_beta))

    # ========== 2. MSE损失（标准化空间） ==========
    if sample_weight is not None:
        mse_a = torch.mean((norm_pred_a - norm_target_a) ** 2 * sample_weight)
        mse_b = torch.mean((norm_pred_b - norm_target_b) ** 2 * sample_weight)
        mse_c = torch.mean((norm_pred_c - norm_target_c) ** 2 * sample_weight)
        mse_beta = torch.mean((norm_pred_beta - norm_target_beta) ** 2 * sample_weight)
    else:
        mse_a = torch.mean((norm_pred_a - norm_target_a) ** 2)
        mse_b = torch.mean((norm_pred_b - norm_target_b) ** 2)
        mse_c = torch.mean((norm_pred_c - norm_target_c) ** 2)
        mse_beta = torch.mean((norm_pred_beta - norm_target_beta) ** 2)

    mae_loss = 0.20 * mae_a + 0.20 * mae_b + 0.25 * mae_c + 0.35 * mae_beta
    mse_loss = 0.20 * mse_a + 0.20 * mse_b + 0.25 * mse_c + 0.35 * mse_beta

    # ========== 3. 体积损失（原始尺度，避免标准化后分母接近0导致爆炸） ==========
    import math
    true_beta_rad = target_beta * math.pi / 180.0
    true_vol = target_a.squeeze(-1) * target_b.squeeze(-1) * target_c.squeeze(-1) * torch.sin(true_beta_rad.squeeze(-1))
    pred_beta_rad = pred_beta * math.pi / 180.0
    pred_vol = pred_a.squeeze(-1) * pred_b.squeeze(-1) * pred_c.squeeze(-1) * torch.sin(pred_beta_rad.squeeze(-1))
    volume_loss = torch.mean(((pred_vol - true_vol) / (true_vol.abs() + 1e-8)) ** 2)

    # ========== 4. 方差匹配损失（标准化空间，目标 std=1） ==========
    pred_a_std = torch.std(norm_pred_a, unbiased=False)
    pred_b_std = torch.std(norm_pred_b, unbiased=False)
    pred_c_std = torch.std(norm_pred_c, unbiased=False)
    pred_beta_std = torch.std(norm_pred_beta, unbiased=False)
    # 标准化后目标 std ≈ 1
    variance_loss = (torch.abs(pred_a_std - 1.0) +
                     torch.abs(pred_b_std - 1.0) +
                     torch.abs(pred_c_std - 1.0) +
                     torch.abs(pred_beta_std - 1.0)) / 4.0

    # ========== 5. 相关性损失（尺度无关，不变） ==========
    def correlation_loss(pred, target):
        pred_centered = pred - torch.mean(pred)
        target_centered = target - torch.mean(target)
        cov = torch.mean(pred_centered * target_centered)
        pred_std = torch.sqrt(torch.mean(pred_centered ** 2) + 1e-8)
        target_std = torch.sqrt(torch.mean(target_centered ** 2) + 1e-8)
        corr = cov / (pred_std * target_std)
        corr = torch.clamp(corr, -1.0, 1.0)
        return torch.relu(0.5 - corr) * 2.0

    corr_loss = (correlation_loss(norm_pred_a, norm_target_a) +
                 correlation_loss(norm_pred_b, norm_target_b) +
                 correlation_loss(norm_pred_c, norm_target_c) +
                 correlation_loss(norm_pred_beta, norm_target_beta)) / 4.0

    # ========== 组合损失 ==========
    loss = 0.70 * mae_loss + 0.15 * mse_loss + 0.06 * volume_loss + 1e-4 * variance_loss + 0.08 * corr_loss

    return loss


def train_epoch(embedding, regressor, dataloader, device, optimizer, max_grad_norm=5.0, target_stats=None, high_value_weight_power=0.0):
    """训练一个epoch"""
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
        
        # 回归器前向传播（输出4维 [a, b, c, β]）
        pred_abcbeta = regressor(x_embed, mask)  # (B, 4)
        
        # 计算损失
        loss = monoclinic_loss_fn(pred_abcbeta, target_cell, device, target_stats, high_value_weight_power)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 计算梯度范数（clip前）
        embedding_grad_norm = 0.0
        regressor_grad_norm = 0.0
        for p in embedding.parameters():
            if p.grad is not None:
                embedding_grad_norm += p.grad.data.norm(2).item() ** 2
        for p in regressor.parameters():
            if p.grad is not None:
                regressor_grad_norm += p.grad.data.norm(2).item() ** 2
        embedding_grad_norm = embedding_grad_norm ** 0.5
        regressor_grad_norm = regressor_grad_norm ** 0.5
        
        all_params = list(embedding.parameters()) + list(regressor.parameters())
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=max_grad_norm)
        optimizer.step()
        
        total_loss += loss.item() * batch_size
        num_samples += batch_size
        total_embedding_grad_norm += embedding_grad_norm
        total_regressor_grad_norm += regressor_grad_norm
        num_batches += 1
        
        del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
        del target_cell, x_embed, pred_abcbeta, loss
    
    avg_embed_grad = total_embedding_grad_norm / num_batches if num_batches > 0 else 0.0
    avg_regr_grad = total_regressor_grad_norm / num_batches if num_batches > 0 else 0.0
    return total_loss / num_samples if num_samples > 0 else 0.0, avg_embed_grad, avg_regr_grad


def eval_epoch(embedding, regressor, dataloader, device, target_stats=None):
    """验证一个epoch，返回损失和参数a, b, c, β的指标"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_pred_b = []
    all_pred_c = []
    all_pred_beta = []
    all_target_a = []
    all_target_b = []
    all_target_c = []
    all_target_beta = []
    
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
            pred_abcbeta = regressor(x_embed, mask)  # (B, 4)
            
            loss = monoclinic_loss_fn(pred_abcbeta, target_cell, device, target_stats)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_abcbeta[:, 0:1].cpu())
            all_pred_b.append(pred_abcbeta[:, 1:2].cpu())
            all_pred_c.append(pred_abcbeta[:, 2:3].cpu())
            all_pred_beta.append(pred_abcbeta[:, 3:4].cpu())
            all_target_a.append(target_cell[:, 0:1].cpu())
            all_target_b.append(target_cell[:, 1:2].cpu())
            all_target_c.append(target_cell[:, 2:3].cpu())
            all_target_beta.append(target_cell[:, 4:5].cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_abcbeta, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()
    all_pred_b = torch.cat(all_pred_b).numpy()
    all_pred_c = torch.cat(all_pred_c).numpy()
    all_pred_beta = torch.cat(all_pred_beta).numpy()
    all_target_a = torch.cat(all_target_a).numpy()
    all_target_b = torch.cat(all_target_b).numpy()
    all_target_c = torch.cat(all_target_c).numpy()
    all_target_beta = torch.cat(all_target_beta).numpy()
    
    # 参数a的指标
    mae_a = float(np.mean(np.abs(all_pred_a - all_target_a)))
    rmse_a = float(np.sqrt(np.mean((all_pred_a - all_target_a) ** 2)))
    ss_res_a = np.sum((all_target_a - all_pred_a) ** 2)
    ss_tot_a = np.sum((all_target_a - np.mean(all_target_a)) ** 2)
    r2_a = float(1 - ss_res_a / ss_tot_a) if ss_tot_a > 0 else 0.0
    
    # 参数b的指标
    mae_b = float(np.mean(np.abs(all_pred_b - all_target_b)))
    rmse_b = float(np.sqrt(np.mean((all_pred_b - all_target_b) ** 2)))
    ss_res_b = np.sum((all_target_b - all_pred_b) ** 2)
    ss_tot_b = np.sum((all_target_b - np.mean(all_target_b)) ** 2)
    r2_b = float(1 - ss_res_b / ss_tot_b) if ss_tot_b > 0 else 0.0
    
    # 参数c的指标
    mae_c = float(np.mean(np.abs(all_pred_c - all_target_c)))
    rmse_c = float(np.sqrt(np.mean((all_pred_c - all_target_c) ** 2)))
    ss_res_c = np.sum((all_target_c - all_pred_c) ** 2)
    ss_tot_c = np.sum((all_target_c - np.mean(all_target_c)) ** 2)
    r2_c = float(1 - ss_res_c / ss_tot_c) if ss_tot_c > 0 else 0.0
    
    # 参数β的指标
    mae_beta = float(np.mean(np.abs(all_pred_beta - all_target_beta)))
    rmse_beta = float(np.sqrt(np.mean((all_pred_beta - all_target_beta) ** 2)))
    ss_res_beta = np.sum((all_target_beta - all_pred_beta) ** 2)
    ss_tot_beta = np.sum((all_target_beta - np.mean(all_target_beta)) ** 2)
    r2_beta = float(1 - ss_res_beta / ss_tot_beta) if ss_tot_beta > 0 else 0.0
    
    return avg_loss, mae_a, mae_b, mae_c, mae_beta, rmse_a, rmse_b, rmse_c, rmse_beta, r2_a, r2_b, r2_c, r2_beta


def test_regressor(embedding, regressor, dataloader, device, target_stats=None):
    """完整测试，输出所有metrics和R²"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_pred_b = []
    all_pred_c = []
    all_pred_beta = []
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
            pred_abcbeta = regressor(x_embed, mask)  # (B, 4)
            
            loss = monoclinic_loss_fn(pred_abcbeta, target_cell, device, target_stats)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_abcbeta[:, 0:1].cpu())
            all_pred_b.append(pred_abcbeta[:, 1:2].cpu())
            all_pred_c.append(pred_abcbeta[:, 2:3].cpu())
            all_pred_beta.append(pred_abcbeta[:, 3:4].cpu())
            all_target.append(target_cell.cpu())
            all_eg_nums.append(eg_idx.cpu() + 1)
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_abcbeta, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()
    all_pred_b = torch.cat(all_pred_b).numpy()
    all_pred_c = torch.cat(all_pred_c).numpy()
    all_pred_beta = torch.cat(all_pred_beta).numpy()
    all_target = torch.cat(all_target).numpy()
    all_eg_nums = torch.cat(all_eg_nums).numpy()
    
    # 单斜晶系：a=a, b=b, c=c, alpha=90°, beta=β, gamma=90°
    all_pred_6d = np.zeros((len(all_pred_a), 6))
    all_pred_6d[:, 0] = all_pred_a.squeeze(-1)  # a
    all_pred_6d[:, 1] = all_pred_b.squeeze(-1)  # b
    all_pred_6d[:, 2] = all_pred_c.squeeze(-1)  # c
    all_pred_6d[:, 3] = 90.0  # alpha
    all_pred_6d[:, 4] = all_pred_beta.squeeze(-1)  # beta
    all_pred_6d[:, 5] = 90.0  # gamma
    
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
    
    # 晶胞体积误差
    import math
    pred_vol = all_pred_6d[:, 0] * all_pred_6d[:, 1] * all_pred_6d[:, 2] * np.sin(all_pred_6d[:, 4] * math.pi / 180.0)
    true_vol = all_target[:, 0] * all_target[:, 1] * all_target[:, 2] * np.sin(all_target[:, 4] * math.pi / 180.0)
    vol_errors = np.abs(pred_vol - true_vol)
    mean_vol_error = float(np.mean(vol_errors))
    
    # 每个EG的指标
    eg_metrics = {}
    for eg_num in MONOCLINIC_EG_NUMS:
        mask = all_eg_nums == eg_num
        if mask.sum() > 0:
            eg_pred_a = all_pred_a[mask]
            eg_pred_b = all_pred_b[mask]
            eg_pred_c = all_pred_c[mask]
            eg_pred_beta = all_pred_beta[mask]
            eg_target_a = all_target[mask, 0:1]
            eg_target_b = all_target[mask, 1:2]
            eg_target_c = all_target[mask, 2:3]
            eg_target_beta = all_target[mask, 4:5]
            
            eg_mae_a = float(np.mean(np.abs(eg_pred_a - eg_target_a)))
            eg_rmse_a = float(np.sqrt(np.mean((eg_pred_a - eg_target_a) ** 2)))
            ss_res_a = np.sum((eg_target_a - eg_pred_a) ** 2)
            ss_tot_a = np.sum((eg_target_a - np.mean(eg_target_a)) ** 2)
            eg_r2_a = float(1 - ss_res_a / ss_tot_a) if ss_tot_a > 0 else 0.0
            
            eg_mae_b = float(np.mean(np.abs(eg_pred_b - eg_target_b)))
            eg_rmse_b = float(np.sqrt(np.mean((eg_pred_b - eg_target_b) ** 2)))
            ss_res_b = np.sum((eg_target_b - eg_pred_b) ** 2)
            ss_tot_b = np.sum((eg_target_b - np.mean(eg_target_b)) ** 2)
            eg_r2_b = float(1 - ss_res_b / ss_tot_b) if ss_tot_b > 0 else 0.0
            
            eg_mae_c = float(np.mean(np.abs(eg_pred_c - eg_target_c)))
            eg_rmse_c = float(np.sqrt(np.mean((eg_pred_c - eg_target_c) ** 2)))
            ss_res_c = np.sum((eg_target_c - eg_pred_c) ** 2)
            ss_tot_c = np.sum((eg_target_c - np.mean(eg_target_c)) ** 2)
            eg_r2_c = float(1 - ss_res_c / ss_tot_c) if ss_tot_c > 0 else 0.0
            
            eg_mae_beta = float(np.mean(np.abs(eg_pred_beta - eg_target_beta)))
            eg_rmse_beta = float(np.sqrt(np.mean((eg_pred_beta - eg_target_beta) ** 2)))
            ss_res_beta = np.sum((eg_target_beta - eg_pred_beta) ** 2)
            ss_tot_beta = np.sum((eg_target_beta - np.mean(eg_target_beta)) ** 2)
            eg_r2_beta = float(1 - ss_res_beta / ss_tot_beta) if ss_tot_beta > 0 else 0.0
            
            eg_metrics[eg_num] = {
                'count': int(mask.sum()),
                'MAE_a': eg_mae_a,
                'RMSE_a': eg_rmse_a,
                'R²_a': eg_r2_a,
                'MAE_b': eg_mae_b,
                'RMSE_b': eg_rmse_b,
                'R²_b': eg_r2_b,
                'MAE_c': eg_mae_c,
                'RMSE_c': eg_rmse_c,
                'R²_c': eg_r2_c,
                'MAE_beta': eg_mae_beta,
                'RMSE_beta': eg_rmse_beta,
                'R²_beta': eg_r2_beta
            }
    
    # 验证对称性约束
    constraint_check = {
        'alpha_90': np.allclose(all_pred_6d[:, 3], 90.0),
        'gamma_90': np.allclose(all_pred_6d[:, 5], 90.0),
    }
    
    results = {
        'avg_loss': avg_loss,
        'num_samples': num_samples,
        'per_param_metrics': per_param_metrics,
        'mean_volume_error': mean_vol_error,
        'volume_errors': vol_errors,
        'eg_metrics': eg_metrics,
        'constraint_check': constraint_check,
        'all_pred_a': all_pred_a,
        'all_pred_b': all_pred_b,
        'all_pred_c': all_pred_c,
        'all_pred_beta': all_pred_beta,
        'all_pred_6d': all_pred_6d,
        'all_target': all_target,
    }
    
    return results


def generate_test_report(results):
    """生成测试报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("MONOCLINIC REGRESSOR TEST REPORT (Phase 5)")
    lines.append("Hard constraint: model outputs only parameters a, b, c, β (4D)")
    lines.append("=" * 60)
    lines.append(f"Test samples: {results['num_samples']}")
    lines.append(f"Average loss: {results['avg_loss']:.4f}")
    lines.append("")
    
    # 对称性约束检查
    lines.append("Symmetry Constraint Check (hard-coded in model):")
    for key, val in results['constraint_check'].items():
        status = "PASS" if val else "FAIL"
        lines.append(f"  {key}: {status}")
    lines.append("")
    
    # 逐参数指标
    lines.append("Per-Parameter Metrics:")
    lines.append("-" * 60)
    lines.append(f"{'Param':<8} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'MAPE(%)':>10}")
    lines.append("-" * 60)
    for name in ['a', 'b', 'c', 'alpha', 'beta', 'gamma']:
        m = results['per_param_metrics'][name]
        lines.append(f"{name:<8} {m['MAE']:>10.4f} {m['RMSE']:>10.4f} {m['R²']:>10.4f} {m['MAPE(%)']:>10.2f}")
    lines.append("-" * 60)
    lines.append("")
    
    # 体积误差
    lines.append(f"Mean Volume Error: {results['mean_volume_error']:.2f} A³")
    lines.append("")
    
    # 每个EG的指标
    lines.append("Per-EG Metrics (parameters a, b, c, β):")
    lines.append("-" * 110)
    lines.append(f"{'EG':<6} {'Count':>6} {'MAE(a)':>10} {'RMSE(a)':>10} {'R²(a)':>10} {'MAE(b)':>10} {'RMSE(b)':>10} {'R²(b)':>10} {'MAE(c)':>10} {'RMSE(c)':>10} {'R²(c)':>10} {'MAE(β)':>10} {'RMSE(β)':>10} {'R²(β)':>10}")
    lines.append("-" * 110)
    for eg_num in MONOCLINIC_EG_NUMS:
        if eg_num in results['eg_metrics']:
            m = results['eg_metrics'][eg_num]
            lines.append(f"EG{eg_num:<4} {m['count']:>6} {m['MAE_a']:>10.4f} {m['RMSE_a']:>10.4f} {m['R²_a']:>10.4f} {m['MAE_b']:>10.4f} {m['RMSE_b']:>10.4f} {m['R²_b']:>10.4f} {m['MAE_c']:>10.4f} {m['RMSE_c']:>10.4f} {m['R²_c']:>10.4f} {m['MAE_beta']:>10.4f} {m['RMSE_beta']:>10.4f} {m['R²_beta']:>10.4f}")
    lines.append("-" * 110)
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def main():
    # ========== 显存优化设置 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    parser = argparse.ArgumentParser(description='Monoclinic Regressor Training - Phase 5')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_monoclinic', help='Checkpoint directory')
    parser.add_argument('--num_samples', type=int, default=None, help='Max total samples to load')
    parser.add_argument('--max_epochs', type=int, default=1000, help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate (regressor uses this, embedding uses 0.5x)')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=10.0, help='Max gradient norm for clipping')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (affects sampling, split, sampler)')
    parser.add_argument('--warmup_epochs', type=int, default=15, help='Warmup epochs (linear warmup from 0 to base_lr)')
    parser.add_argument('--restart_T0', type=int, default=400, help='CosineAnnealingWarmRestarts: first restart period (epochs)')
    parser.add_argument('--restart_Tmult', type=int, default=2, help='CosineAnnealingWarmRestarts: T_i multiplier after each restart')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test ratio')
    parser.add_argument('--auto_resume', action='store_true', help='Auto resume from checkpoint')
    parser.add_argument('--no_resume', action='store_true', help='Do not resume training')
    parser.add_argument('--early_stop_patience', type=int, default=30, help='Early stop patience')
    parser.add_argument('--no_early_stop', action='store_true', help='Disable early stopping')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate (floor for scheduler). Default: 1e-6')
    parser.add_argument('--high_value_weight_power', type=float, default=0.0, help='High-value sample weight power (0=disabled, >0=enabled, higher=more weight on high values)')
    parser.add_argument('--high_value_oversample_factor', type=float, default=1.0, help='Oversampling factor for high-value samples (1.0=no oversampling, 2.0=double high-value samples)')
    parser.add_argument('--high_value_percentile', type=float, default=75.0, help='Percentile threshold for high-value samples (default: 75th percentile)')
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
    print("Phase 5: Monoclinic Regressor Only Training")
    print(f"Monoclinic EG numbers: {MONOCLINIC_EG_NUMS}")
    print(f"Number of monoclinic EGs: {len(MONOCLINIC_EG_NUMS)}")
    print("Hard constraint: a≠b≠c, alpha=gamma=90°")
    print("Model output: 4D (parameters a, b, c, β only, never expanded to 6D)")
    print(f"Early stopping: {'DISABLED' if not use_early_stop else f'enabled (starts after epoch 200, patience={early_stop_patience}, min_delta={early_stop_min_delta})'}")
    
    # ========== 加载数据集并筛选monoclinic样本 ==========
    print("\nLoading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=20)
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # 筛选monoclinic样本
    print("Filtering monoclinic samples...")
    monoclinic_indices = filter_monoclinic_samples(full_dataset)
    print(f"Monoclinic samples found: {len(monoclinic_indices)}")
    
    if len(monoclinic_indices) == 0:
        print("ERROR: No monoclinic samples found in dataset!")
        return
    
    # 限制样本数（随机采样）
    if args.num_samples is not None and args.num_samples < len(monoclinic_indices):
        rng = np.random.RandomState(seed)
        monoclinic_indices = list(rng.choice(monoclinic_indices, size=args.num_samples, replace=False))
        print(f"Randomly sampled {args.num_samples} monoclinic samples")
    
    # 创建monoclinic子集
    monoclinic_dataset = Subset(full_dataset, monoclinic_indices)
    actual_samples = len(monoclinic_dataset)
    print(f"Actual monoclinic samples used: {actual_samples}")
    
    # 按EG划分数据集（确保每个EG都有训练/验证/测试样本）
    print("\nSplitting dataset by EG...")
    eg_to_indices = {}
    for idx in monoclinic_indices:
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
    
    # ========== 高值样本过采样 ==========
    if args.high_value_oversample_factor > 1.0:
        print(f"\nApplying high-value oversampling (factor={args.high_value_oversample_factor}, percentile={args.high_value_percentile})...")
        # 获取训练集的目标值
        train_targets = []
        for idx in train_indices:
            sample = full_dataset[idx]
            cell = sample['cell_params']
            train_targets.append(torch.tensor([cell[0], cell[1], cell[2], cell[4]]))  # a, b, c, β
        train_targets = torch.stack(train_targets)  # (N, 4)
        
        # 计算每个参数的阈值（百分位）
        thresholds = torch.quantile(train_targets, args.high_value_percentile / 100.0, dim=0)  # (4,)
        
        # 找出高值样本（任一参数超过阈值）
        is_high_value = (train_targets >= thresholds).any(dim=1)  # (N,)
        high_value_indices = [train_indices[i] for i in range(len(train_indices)) if is_high_value[i]]
        
        # 过采样高值样本
        if len(high_value_indices) > 0:
            original_count = len(train_indices)
            oversample_count = int(len(high_value_indices) * (args.high_value_oversample_factor - 1.0))
            rng = np.random.RandomState(seed)
            extra_indices = [high_value_indices[i] for i in rng.randint(0, len(high_value_indices), oversample_count)]
            train_indices.extend(extra_indices)
            print(f"  Original train samples: {original_count} -> After oversampling: {len(train_indices)}")
            print(f"  High-value samples: {len(high_value_indices)} ({len(high_value_indices)/original_count*100:.1f}%)")
            print(f"  Added {oversample_count} oversampled high-value samples")
    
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
        all_targets.append(torch.tensor([cell[0], cell[1], cell[2], cell[4]]))  # a, b, c, β (beta at index 4)
    all_targets = torch.stack(all_targets)  # (N, 4)
    
    target_stats = {
        'mean': all_targets.mean(dim=0).to(device),  # (4,)
        'std': all_targets.std(dim=0).to(device)     # (4,)
    }
    # 防止std为0导致除零
    for k in ['std']:
        target_stats[k] = torch.clamp(target_stats[k], min=1e-8)
    print(f"Target statistics (train set):")
    print(f"  a: mean={target_stats['mean'][0]:.4f}, std={target_stats['std'][0]:.4f}")
    print(f"  b: mean={target_stats['mean'][1]:.4f}, std={target_stats['std'][1]:.4f}")
    print(f"  c: mean={target_stats['mean'][2]:.4f}, std={target_stats['std'][2]:.4f}")
    print(f"  β: mean={target_stats['mean'][3]:.4f}, std={target_stats['std'][3]:.4f}")
    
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
    
    # 单斜晶系回归器（CNN+Transformer，硬约束：只输出4维参数a, b, c, β）
    regressor = MonoclinicRegressor(d_model=256, dropout=0.3)
    regressor.to(device)
    trainable_params = sum(p.numel() for p in regressor.parameters() if p.requires_grad)
    print(f"Monoclinic regressor parameters (trainable): {trainable_params:,}")
    print(f"  Output dimension: {regressor.num_optimizable} (parameters a, b, c, β)")
    print(f"  Hard constraint: alpha=gamma=90° (fixed in model)")
    
    # 优化器（同时优化embedding和regressor）
    optimizer = optim.AdamW([
        {'params': embedding.parameters(), 'lr': learning_rate * 0.5},  # embedding使用0.5x学习率
        {'params': regressor.parameters(), 'lr': learning_rate}
    ], weight_decay=weight_decay)
    
    # 学习率调度器：Warmup + CosineAnnealingWarmRestarts
    warmup_epochs = args.warmup_epochs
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
    print(f"\nStarting monoclinic regressor training ({max_epochs} epochs)...")
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = MonoclinicTrainingHistory()
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            train_loss, embed_grad_norm, regr_grad_norm = train_epoch(embedding, regressor, train_loader, device, optimizer, args.max_grad_norm, target_stats, args.high_value_weight_power)
            val_loss, val_mae_a, val_mae_b, val_mae_c, val_mae_beta, val_rmse_a, val_rmse_b, val_rmse_c, val_rmse_beta, val_r2_a, val_r2_b, val_r2_c, val_r2_beta = eval_epoch(embedding, regressor, val_loader, device, target_stats)
            
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            scheduler.step()
            all_lrs = scheduler.get_last_lr()       # [emb_lr, reg_lr]
            current_lr = all_lrs[1]                  # 用 regressor LR 作为代表值存入 history
            
            epoch_time = time.time() - epoch_start_time
            
            history.append(train_loss, val_loss, val_mae_a, val_mae_b, val_mae_c, val_mae_beta,
                          val_rmse_a, val_rmse_b, val_rmse_c, val_rmse_beta,
                          val_r2_a, val_r2_b, val_r2_c, val_r2_beta, current_lr, epoch_time)
            
            if (epoch + 1) % 10 == 0 or epoch == start_epoch:
                print(f"\nEpoch {epoch+1}/{max_epochs}")
                print(f"Time: {epoch_time:.2f}s | LR: {current_lr:.6f}")
                print(f"Train Loss: {train_loss:.4f} | Embed Grad: {embed_grad_norm:.4f} | Regr Grad: {regr_grad_norm:.4f}")
                print(f"Val Loss: {val_loss:.4f} | MAE(a): {val_mae_a:.4f} | MAE(b): {val_mae_b:.4f} | MAE(c): {val_mae_c:.4f} | MAE(β): {val_mae_beta:.4f}")
                print(f"R²(a): {val_r2_a:.4f} | R²(b): {val_r2_b:.4f} | R²(c): {val_r2_c:.4f} | R²(β): {val_r2_beta:.4f}")
            
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                os.makedirs('models_monoclinic', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_monoclinic/best_monoclinic_regressor.pth')
                epochs_without_improvement = 0
                if (epoch + 1) % 10 == 0 or epoch == start_epoch:
                    print("Saved best model to models_monoclinic/best_monoclinic_regressor.pth")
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
                os.makedirs('models_monoclinic', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_monoclinic/best_monoclinic_regressor_final.pth')
                print("Saved final model weights")
                break
        else:
            save_checkpoint(max_epochs - 1, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            os.makedirs('models_monoclinic', exist_ok=True)
            torch.save({
                'embedding_state_dict': embedding.state_dict(),
                'regressor_state_dict': regressor.state_dict(),
            }, 'models_monoclinic/best_monoclinic_regressor_final.pth')
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history.save_to_json(os.path.join('./reports_monoclinic', f'training_history_interrupted_{timestamp}.json'))
        history.plot_losses('./reports_monoclinic')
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
    
    print(f"\nMonoclinic regressor training complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history.save_to_json(os.path.join('./reports_monoclinic', f'training_history_{timestamp}.json'))
    history.plot_losses('./reports_monoclinic')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting monoclinic regressor test evaluation...")
    print("=" * 60)
    
    # 加载最佳模型
    print("Loading best model weights...")
    checkpoint = torch.load('models_monoclinic/best_monoclinic_regressor.pth', map_location=device)
    embedding.load_state_dict(checkpoint['embedding_state_dict'])
    regressor.load_state_dict(checkpoint['regressor_state_dict'])
    
    test_results = test_regressor(embedding, regressor, test_loader, device, target_stats)
    test_report = generate_test_report(test_results)
    print(test_report)
    
    # 保存测试报告
    os.makedirs('reports_monoclinic', exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join('reports_monoclinic', f'test_monoclinic_report_{timestamp}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(test_report)
    print(f"\nTest report saved to: {report_path}")
    
    # 保存预测值散点图（a, b, c, β）
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    axes[0, 0].scatter(test_results['all_target'][:, 0], test_results['all_pred_a'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 0].min(), test_results['all_pred_a'].min())
    max_val = max(test_results['all_target'][:, 0].max(), test_results['all_pred_a'].max())
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[0, 0].set_xlabel('True a (Angstrom)', fontsize=12)
    axes[0, 0].set_ylabel('Predicted a (Angstrom)', fontsize=12)
    r2_a = test_results['per_param_metrics']['a']['R²']
    axes[0, 0].set_title(f'Parameter a (R²={r2_a:.4f})', fontsize=13)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(test_results['all_target'][:, 1], test_results['all_pred_b'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 1].min(), test_results['all_pred_b'].min())
    max_val = max(test_results['all_target'][:, 1].max(), test_results['all_pred_b'].max())
    axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[0, 1].set_xlabel('True b (Angstrom)', fontsize=12)
    axes[0, 1].set_ylabel('Predicted b (Angstrom)', fontsize=12)
    r2_b = test_results['per_param_metrics']['b']['R²']
    axes[0, 1].set_title(f'Parameter b (R²={r2_b:.4f})', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].scatter(test_results['all_target'][:, 2], test_results['all_pred_c'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 2].min(), test_results['all_pred_c'].min())
    max_val = max(test_results['all_target'][:, 2].max(), test_results['all_pred_c'].max())
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[1, 0].set_xlabel('True c (Angstrom)', fontsize=12)
    axes[1, 0].set_ylabel('Predicted c (Angstrom)', fontsize=12)
    r2_c = test_results['per_param_metrics']['c']['R²']
    axes[1, 0].set_title(f'Parameter c (R²={r2_c:.4f})', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].scatter(test_results['all_target'][:, 4], test_results['all_pred_beta'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 4].min(), test_results['all_pred_beta'].min())
    max_val = max(test_results['all_target'][:, 4].max(), test_results['all_pred_beta'].max())
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[1, 1].set_xlabel('True β (degree)', fontsize=12)
    axes[1, 1].set_ylabel('Predicted β (degree)', fontsize=12)
    r2_beta = test_results['per_param_metrics']['beta']['R²']
    axes[1, 1].set_title(f'Angle β (R²={r2_beta:.4f})', fontsize=13)
    axes[1, 1].grid(True, alpha=0.3)
    
    fig.suptitle('Monoclinic Regressor: Predicted vs True', fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join('reports_monoclinic', f'pred_vs_true_{timestamp}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Prediction scatter plot saved to: reports_monoclinic/pred_vs_true_{timestamp}.png")
    
    print("\nPhase 5 monoclinic regressor training complete!")


if __name__ == '__main__':
    main()
