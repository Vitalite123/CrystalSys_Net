"""
正交晶系回归器独立训练脚本 - Phase 5
仅训练orthorhombic晶系的CNN+Transformer回归器

对称性硬约束在模型建立时固化：
- 正交晶系只优化参数 a, b, c
- 回归头输出维度 = 3
- 数据在任何时候都不展开为6维
- 训练/验证/测试全程使用3维输出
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
from src.orthorhombic_regressor import OrthorhombicRegressor, count_parameters
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 正交晶系对应的EG编号 (1-101)
ORTHORHOMBIC_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'orthorhombic']
ORTHORHOMBIC_EG_INDICES = [eg - 1 for eg in ORTHORHOMBIC_EG_NUMS]  # 0-100 索引


class OrthorhombicTrainingHistory:
    """正交晶系回归器训练历史"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae_a': [], 'val_mae_b': [], 'val_mae_c': [],
            'val_rmse_a': [], 'val_rmse_b': [], 'val_rmse_c': [],
            'val_r2_a': [], 'val_r2_b': [], 'val_r2_c': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, val_loss, val_mae_a, val_mae_b, val_mae_c,
               val_rmse_a, val_rmse_b, val_rmse_c,
               val_r2_a, val_r2_b, val_r2_c, lr, epoch_time):
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['val_mae_a'].append(float(val_mae_a))
        self.history['val_mae_b'].append(float(val_mae_b))
        self.history['val_mae_c'].append(float(val_mae_c))
        self.history['val_rmse_a'].append(float(val_rmse_a))
        self.history['val_rmse_b'].append(float(val_rmse_b))
        self.history['val_rmse_c'].append(float(val_rmse_c))
        self.history['val_r2_a'].append(float(val_r2_a))
        self.history['val_r2_b'].append(float(val_r2_b))
        self.history['val_r2_c'].append(float(val_r2_c))
        self.history['learning_rate'].append(float(lr))
        self.history['epoch_time'].append(float(epoch_time))
    
    def save_to_json(self, filepath):
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports_orthorhombic'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Orthorhombic Regressor Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'orthorhombic_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # MAE 曲线
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_mae_b'], 'orange', label='MAE(b)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_mae_c'], 'purple', label='MAE(c)', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('MAE (Angstrom)', fontsize=12)
        ax2.set_title('Orthorhombic Regressor - MAE', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'orthorhombic_mae.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # R² 曲线
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['val_r2_a'], 'g-', label='R²(a)', linewidth=1.5)
        ax3.plot(epochs, self.history['val_r2_b'], 'orange', label='R²(b)', linewidth=1.5)
        ax3.plot(epochs, self.history['val_r2_c'], 'purple', label='R²(c)', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('R²', fontsize=12)
        ax3.set_title('Orthorhombic Regressor - R²', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'orthorhombic_r2.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        # 汇总图
        fig4, axes = plt.subplots(1, 3, figsize=(18, 5))
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Training', linewidth=1)
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Validation', linewidth=1)
        axes[0].set_title('Loss', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_mae_b'], 'orange', label='MAE(b)', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_mae_c'], 'purple', label='MAE(c)', linewidth=1.5)
        axes[1].set_title('MAE', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(epochs, self.history['val_r2_a'], 'g-', label='R²(a)', linewidth=1.5)
        axes[2].plot(epochs, self.history['val_r2_b'], 'orange', label='R²(b)', linewidth=1.5)
        axes[2].plot(epochs, self.history['val_r2_c'], 'purple', label='R²(c)', linewidth=1.5)
        axes[2].set_title('R²', fontsize=12)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        fig4.suptitle('Orthorhombic Regressor Training Summary', fontsize=14)
        plt.tight_layout()
        fig4.savefig(os.path.join(output_dir, 'orthorhombic_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        print(f"Orthorhombic regressor plots saved to: {output_dir}")


def filter_orthorhombic_samples(dataset):
    """从数据集中筛选orthorhombic晶系样本（pandas向量化过滤，避免逐个加载样本）"""
    orthorhombic_eg_nums = set()
    for eg_num in range(1, 102):
        if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'orthorhombic':
            orthorhombic_eg_nums.add(eg_num)
    
    df = dataset.dataset_df
    # 提取EG编号数字
    eg_nums = df['eg_id'].apply(lambda x: int(x.replace('EG', '')))
    # 向量化筛选
    orthorhombic_indices = eg_nums[eg_nums.isin(orthorhombic_eg_nums)].index.tolist()
    return orthorhombic_indices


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


def save_checkpoint(epoch, embedding, model, optimizer, scheduler, best_val_loss, checkpoint_dir='checkpoints_orthorhombic', uncertainty=None):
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
    if uncertainty is not None:
        checkpoint['uncertainty_state_dict'] = uncertainty.state_dict()
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(checkpoint_path, embedding, model, optimizer=None, scheduler=None, uncertainty=None):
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

    if uncertainty is not None and checkpoint.get('uncertainty_state_dict'):
        uncertainty.load_state_dict(checkpoint['uncertainty_state_dict'])
        sig_a, sig_b, sig_c = uncertainty.get_sigmas()
        print(f"  Uncertainty weights restored: sigma_a={sig_a:.4f}, sigma_b={sig_b:.4f}, sigma_c={sig_c:.4f}")

    print(f"Resumed from {checkpoint_path}")
    print(f"Resumed to epoch {checkpoint['epoch']}")
    print(f"Best val loss: {checkpoint['best_val_loss']:.4f}")

    return checkpoint


class UncertaintyWeights(nn.Module):
    """
    Inverse Uncertainty Weighting（反转版 Kendall et al., CVPR 2018）

    标准 UW: L_i / (2*sigma_i^2) + log(sigma_i)
      → sigma 大 → 权重小（"放弃"难任务）← 不适合我们的场景

    反转公式: L_i * sigma_i^2 / 2 + 1 / sigma_i
      → sigma 大 → 权重大（"加强"难任务）✓

    初始化：c 用更大的 sigma → 更大的初始权重。
    sigma 被 clamp 到 [sigma_min, sigma_max)，防止极端值。
    """

    def __init__(self, init_sigmas=(1.0, 1.0, 1.3), sigma_min=0.5, sigma_max=5.0):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        # 初始化：c 用更大的 sigma → 更大的初始权重（c 难 → 多关注）
        self.log_sigma_a = nn.Parameter(torch.tensor(math.log(init_sigmas[0])))
        self.log_sigma_b = nn.Parameter(torch.tensor(math.log(init_sigmas[1])))
        self.log_sigma_c = nn.Parameter(torch.tensor(math.log(init_sigmas[2])))

    def forward(self, loss_a, loss_b, loss_c):
        """
        Inverse uncertainty 加权：sigma 大 = 权重大。

        公式: L_i * sigma_i^2 / 2 + 1 / sigma_i
        """
        sigma_a = torch.clamp(self.log_sigma_a.exp(), min=self.sigma_min, max=self.sigma_max)
        sigma_b = torch.clamp(self.log_sigma_b.exp(), min=self.sigma_min, max=self.sigma_max)
        sigma_c = torch.clamp(self.log_sigma_c.exp(), min=self.sigma_min, max=self.sigma_max)

        weighted = (
            loss_a * sigma_a ** 2 / 2 + 1.0 / sigma_a +
            loss_b * sigma_b ** 2 / 2 + 1.0 / sigma_b +
            loss_c * sigma_c ** 2 / 2 + 1.0 / sigma_c
        )
        return weighted

    def get_sigmas(self):
        """返回当前各维度的 sigma 值（clamp 后），用于日志打印"""
        return (
            torch.clamp(self.log_sigma_a.exp(), min=self.sigma_min, max=self.sigma_max).item(),
            torch.clamp(self.log_sigma_b.exp(), min=self.sigma_min, max=self.sigma_max).item(),
            torch.clamp(self.log_sigma_c.exp(), min=self.sigma_min, max=self.sigma_max).item(),
        )

    def get_effective_weights(self):
        """返回各维度的有效权重 sigma^2/2，用于理解调度行为"""
        sa, sb, sc = self.get_sigmas()
        return (sa**2 / 2, sb**2 / 2, sc**2 / 2)


def orthorhombic_loss_fn(pred_abc, target_cell, device, uncertainty=None, target_stats=None):
    """
    正交晶系专属损失函数
    目标值归一化：pred 和 target 都转换到标准化空间 (target - mean) / std
    解决"预测均值即最优"的局部最优陷阱

    Args:
        pred_abc: (B, 3) - 预测的参数 [a, b, c]（原始尺度）
        target_cell: (B, 6) - 真实晶胞参数 [a, b, c, alpha, beta, gamma]（原始尺度）
        device: 计算设备
        uncertainty: UncertaintyWeights 实例（可选）
        target_stats: dict - {'mean': [mean_a, mean_b, mean_c], 'std': [std_a, std_b, std_c]}
    """
    target_a = target_cell[:, 0:1]  # (B, 1)
    target_b = target_cell[:, 1:2]  # (B, 1)
    target_c = target_cell[:, 2:3]  # (B, 1)

    pred_a = pred_abc[:, 0:1]  # (B, 1)
    pred_b = pred_abc[:, 1:2]  # (B, 1)
    pred_c = pred_abc[:, 2:3]  # (B, 1)

    # ========== 目标值归一化 ==========
    if target_stats is not None:
        mean_a, mean_b, mean_c = target_stats['mean']
        std_a, std_b, std_c = target_stats['std']
        # 标准化到零均值单位方差空间
        norm_pred_a = (pred_a - mean_a) / std_a
        norm_target_a = (target_a - mean_a) / std_a
        norm_pred_b = (pred_b - mean_b) / std_b
        norm_target_b = (target_b - mean_b) / std_b
        norm_pred_c = (pred_c - mean_c) / std_c
        norm_target_c = (target_c - mean_c) / std_c
    else:
        # 无统计量时退化为原始值
        norm_pred_a, norm_target_a = pred_a, target_a
        norm_pred_b, norm_target_b = pred_b, target_b
        norm_pred_c, norm_target_c = pred_c, target_c

    # ========== 1. MAE损失（标准化空间） ==========
    mae_a = torch.mean(torch.abs(norm_pred_a - norm_target_a))
    mae_b = torch.mean(torch.abs(norm_pred_b - norm_target_b))
    mae_c = torch.mean(torch.abs(norm_pred_c - norm_target_c))

    # ========== 2. MSE损失（标准化空间） ==========
    mse_a = torch.mean((norm_pred_a - norm_target_a) ** 2)
    mse_b = torch.mean((norm_pred_b - norm_target_b) ** 2)
    mse_c = torch.mean((norm_pred_c - norm_target_c) ** 2)

    # ========== Uncertainty Weighting ==========
    if uncertainty is not None:
        dim_loss_a = mae_a + mse_a
        dim_loss_b = mae_b + mse_b
        dim_loss_c = mae_c + mse_c
        task_loss = uncertainty(dim_loss_a, dim_loss_b, dim_loss_c)
        mae_loss = (mae_a + mae_b + mae_c) / 3.0
        mse_loss = (mse_a + mse_b + mse_c) / 3.0
    else:
        mae_loss = 0.30 * mae_a + 0.30 * mae_b + 0.40 * mae_c
        mse_loss = 0.30 * mse_a + 0.30 * mse_b + 0.40 * mse_c
        task_loss = 0.95 * mae_loss + 0.01 * mse_loss

    # ========== 3. 体积损失（原始尺度，避免标准化后分母接近0导致爆炸） ==========
    pred_vol = pred_abc[:, 0] * pred_abc[:, 1] * pred_abc[:, 2]
    true_vol = target_a.squeeze() * target_b.squeeze() * target_c.squeeze()
    volume_loss = torch.mean(((pred_vol - true_vol) / (true_vol.abs() + 1e-8)) ** 2)

    # ========== 4. 方差匹配损失（标准化空间，目标 std=1） ==========
    pred_a_std = torch.std(norm_pred_a, unbiased=False)
    pred_b_std = torch.std(norm_pred_b, unbiased=False)
    pred_c_std = torch.std(norm_pred_c, unbiased=False)
    # 标准化后目标 std ≈ 1
    variance_loss = (torch.abs(pred_a_std - 1.0) +
                     torch.abs(pred_b_std - 1.0) +
                     torch.abs(pred_c_std - 1.0)) / 3.0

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
                 correlation_loss(norm_pred_c, norm_target_c)) / 3.0

    # ========== 组合损失 ==========
    if uncertainty is not None:
        loss = task_loss + 0.03 * volume_loss + 1e-6 * variance_loss + 0.05 * corr_loss
    else:
        loss = 0.70 * mae_loss + 0.20 * mse_loss + 0.04 * volume_loss + 1e-6 * variance_loss + 0.05 * corr_loss

    return loss


def train_epoch(embedding, regressor, dataloader, device, optimizer, uncertainty=None, max_grad_norm=5.0, target_stats=None):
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
        
        # 回归器前向传播（输出3维 [a, b, c]）
        pred_abc = regressor(x_embed, mask)  # (B, 3)
        
        # 计算损失
        loss = orthorhombic_loss_fn(pred_abc, target_cell, device, uncertainty, target_stats)
        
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
        del target_cell, x_embed, pred_abc, loss
    
    avg_embedding_grad_norm = total_embedding_grad_norm / num_batches if num_batches > 0 else 0.0
    avg_regressor_grad_norm = total_regressor_grad_norm / num_batches if num_batches > 0 else 0.0
    
    return total_loss / num_samples if num_samples > 0 else 0.0, avg_embedding_grad_norm, avg_regressor_grad_norm


def eval_epoch(embedding, regressor, dataloader, device, uncertainty=None, target_stats=None):
    """验证一个epoch，返回损失和参数a,b,c的指标"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_abc = []
    all_target_abc = []
    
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
            pred_abc = regressor(x_embed, mask)  # (B, 3)
            
            loss = orthorhombic_loss_fn(pred_abc, target_cell, device, uncertainty, target_stats)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_abc.append(pred_abc.cpu())
            all_target_abc.append(target_cell[:, 0:3].cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_abc, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_abc = torch.cat(all_pred_abc).numpy()  # (N, 3)
    all_target_abc = torch.cat(all_target_abc).numpy()  # (N, 3)
    
    # 参数a, b, c的指标
    mae_a = float(np.mean(np.abs(all_pred_abc[:, 0:1] - all_target_abc[:, 0:1])))
    mae_b = float(np.mean(np.abs(all_pred_abc[:, 1:2] - all_target_abc[:, 1:2])))
    mae_c = float(np.mean(np.abs(all_pred_abc[:, 2:3] - all_target_abc[:, 2:3])))
    
    rmse_a = float(np.sqrt(np.mean((all_pred_abc[:, 0:1] - all_target_abc[:, 0:1]) ** 2)))
    rmse_b = float(np.sqrt(np.mean((all_pred_abc[:, 1:2] - all_target_abc[:, 1:2]) ** 2)))
    rmse_c = float(np.sqrt(np.mean((all_pred_abc[:, 2:3] - all_target_abc[:, 2:3]) ** 2)))
    
    def calc_r2(pred, target):
        ss_res = np.sum((target - pred) ** 2)
        ss_tot = np.sum((target - np.mean(target)) ** 2)
        return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    r2_a = calc_r2(all_pred_abc[:, 0:1], all_target_abc[:, 0:1])
    r2_b = calc_r2(all_pred_abc[:, 1:2], all_target_abc[:, 1:2])
    r2_c = calc_r2(all_pred_abc[:, 2:3], all_target_abc[:, 2:3])
    
    return avg_loss, mae_a, mae_b, mae_c, rmse_a, rmse_b, rmse_c, r2_a, r2_b, r2_c


def test_regressor(embedding, regressor, dataloader, device, uncertainty=None, target_stats=None):
    """完整测试，输出所有metrics和R²"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_abc = []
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
            pred_abc = regressor(x_embed, mask)  # (B, 3)
            
            loss = orthorhombic_loss_fn(pred_abc, target_cell, device, uncertainty, target_stats)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_abc.append(pred_abc.cpu())
            all_target.append(target_cell.cpu())
            all_eg_nums.append(eg_idx.cpu() + 1)  # 1-101
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_abc, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_abc = torch.cat(all_pred_abc).numpy()  # (N, 3)
    all_target = torch.cat(all_target).numpy()  # (N, 6)
    all_eg_nums = torch.cat(all_eg_nums).numpy()  # (N,)
    
    # 正交晶系：α=β=γ=90°
    # 构建完整的6维预测（仅用于报告，模型内部始终是3维）
    all_pred_6d = np.zeros((len(all_pred_abc), 6))
    all_pred_6d[:, 0] = all_pred_abc[:, 0]  # a
    all_pred_6d[:, 1] = all_pred_abc[:, 1]  # b
    all_pred_6d[:, 2] = all_pred_abc[:, 2]  # c
    all_pred_6d[:, 3] = 90.0  # alpha
    all_pred_6d[:, 4] = 90.0  # beta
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
            'MAPE': mape_val
        }
    
    # 晶胞体积误差
    pred_vol = all_pred_6d[:, 0] * all_pred_6d[:, 1] * all_pred_6d[:, 2]
    true_vol = all_target[:, 0] * all_target[:, 1] * all_target[:, 2]
    vol_errors = np.abs(pred_vol - true_vol)
    mean_vol_error = float(np.mean(vol_errors))
    
    # 每个EG的指标
    eg_metrics = {}
    for eg_num in ORTHORHOMBIC_EG_NUMS:
        mask = all_eg_nums == eg_num
        if mask.sum() > 0:
            eg_pred_abc = all_pred_abc[mask]
            eg_target_abc = all_target[mask, 0:3]
            eg_mae = float(np.mean(np.abs(eg_pred_abc - eg_target_abc)))
            eg_rmse = float(np.sqrt(np.mean((eg_pred_abc - eg_target_abc) ** 2)))
            ss_res = np.sum((eg_target_abc - eg_pred_abc) ** 2)
            ss_tot = np.sum((eg_target_abc - np.mean(eg_target_abc)) ** 2)
            eg_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            eg_metrics[eg_num] = {
                'count': int(mask.sum()),
                'MAE_abc': eg_mae,
                'RMSE_abc': eg_rmse,
                'R²_abc': eg_r2
            }
    
    # 验证对称性约束是否正确（α=β=γ=90°）
    constraint_check = {
        'alpha_90': np.allclose(all_pred_6d[:, 3], 90.0),
        'beta_90': np.allclose(all_pred_6d[:, 4], 90.0),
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
        'all_pred_abc': all_pred_abc,
        'all_pred_6d': all_pred_6d,
        'all_target': all_target,
    }
    
    return results


def generate_test_report(results):
    """生成测试报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("ORTHORHOMBIC REGRESSOR TEST REPORT (Phase 5)")
    lines.append("Hard constraint: model outputs only parameters a, b, c (3D)")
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
        lines.append(f"{name:<8} {m['MAE']:>10.4f} {m['RMSE']:>10.4f} {m['R²']:>10.4f} {m['MAPE']:>10.2f}")
    lines.append("-" * 60)
    lines.append("")
    
    # 体积误差
    lines.append(f"Mean Volume Error: {results['mean_volume_error']:.2f} A³")
    lines.append("")
    
    # 每个EG的指标
    lines.append("Per-EG Metrics (parameters a, b, c):")
    lines.append("-" * 60)
    lines.append(f"{'EG':<6} {'Count':>6} {'MAE(abc)':>10} {'RMSE(abc)':>10} {'R²(abc)':>10}")
    lines.append("-" * 60)
    for eg_num in ORTHORHOMBIC_EG_NUMS:
        if eg_num in results['eg_metrics']:
            m = results['eg_metrics'][eg_num]
            lines.append(f"EG{eg_num:<4} {m['count']:>6} {m['MAE_abc']:>10.4f} {m['RMSE_abc']:>10.4f} {m['R²_abc']:>10.4f}")
    lines.append("-" * 60)
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def main():
    # ========== 显存优化设置 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    parser = argparse.ArgumentParser(description='Orthorhombic Regressor Training - Phase 5')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_orthorhombic', help='Checkpoint directory')
    parser.add_argument('--num_samples', type=int, default=None, help='Max total samples to load')
    parser.add_argument('--max_epochs', type=int, default=1000, help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate (regressor uses this, embedding uses 0.5x)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=10.0, help='Max gradient norm for clipping (increased for Uncertainty Weighting)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (affects sampling, split, sampler)')
    parser.add_argument('--warmup_epochs', type=int, default=15, help='Warmup epochs (linear warmup from 0 to base_lr)')
    parser.add_argument('--restart_T0', type=int, default=400, help='CosineAnnealingWarmRestarts: first restart period (epochs)')
    parser.add_argument('--restart_Tmult', type=int, default=2, help='CosineAnnealingWarmRestarts: T_i multiplier after each restart')
    parser.add_argument('--uw_init_sigmas', type=float, nargs=3, default=[1.0, 1.0, 1.3],
                        metavar=('SIG_A', 'SIG_B', 'SIG_C'),
                        help='Inverse Uncertainty init sigmas for (a,b,c). Larger sigma = higher weight. Default: 1.0 1.0 1.3 (c gets ~70%% more weight)')
    parser.add_argument('--uw_sigma_min', type=float, default=0.5,
                        help='Inverse Uncertainty sigma minimum clamp (prevents weight -> 0). Default: 0.5')
    parser.add_argument('--uw_sigma_max', type=float, default=2.0,
                        help='Inverse Uncertainty sigma maximum clamp (prevents weight explosion). Default: 5.0')
    parser.add_argument('--use_uncertainty', action='store_true',
                        help='Enable (Inverse) Uncertainty Weighting for a/b/c loss balancing. Default: off (uses fixed 0.3/0.3/0.4)')
    parser.add_argument('--uw_lr_scale', type=float, default=0.3,
                        help='Uncertainty parameter LR scale relative to base LR. Default: 0.3x')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test ratio')
    parser.add_argument('--auto_resume', action='store_true', help='Auto resume from checkpoint')
    parser.add_argument('--no_resume', action='store_true', help='Do not resume training')
    parser.add_argument('--early_stop_patience', type=int, default=30, help='Early stop patience')
    parser.add_argument('--no_early_stop', action='store_true', help='Disable early stopping')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate (floor for scheduler). Default: 1e-6')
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
    print("Phase 5: Orthorhombic Regressor Only Training")
    print(f"Orthorhombic EG numbers: {ORTHORHOMBIC_EG_NUMS}")
    print(f"Number of orthorhombic EGs: {len(ORTHORHOMBIC_EG_NUMS)}")
    print("Hard constraint: a≠b≠c, alpha=beta=gamma=90°")
    print("Model output: 3D (parameters a, b, c only, never expanded to 6D)")
    print(f"Early stopping: {'DISABLED' if not use_early_stop else f'enabled (starts after epoch 200, patience={early_stop_patience}, min_delta={early_stop_min_delta})'}")
    
    # ========== 加载数据集并筛选orthorhombic样本 ==========
    print("\nLoading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=20)
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # 筛选orthorhombic样本
    print("Filtering orthorhombic samples...")
    orthorhombic_indices = filter_orthorhombic_samples(full_dataset)
    print(f"Orthorhombic samples found: {len(orthorhombic_indices)}")
    
    if len(orthorhombic_indices) == 0:
        print("ERROR: No orthorhombic samples found in dataset!")
        return
    
    # 限制样本数（随机采样）
    if args.num_samples is not None and args.num_samples < len(orthorhombic_indices):
        rng = np.random.RandomState(seed)
        orthorhombic_indices = list(rng.choice(orthorhombic_indices, size=args.num_samples, replace=False))
        print(f"Randomly sampled {args.num_samples} orthorhombic samples")
    
    # 创建orthorhombic子集
    orthorhombic_dataset = Subset(full_dataset, orthorhombic_indices)
    actual_samples = len(orthorhombic_dataset)
    print(f"Actual orthorhombic samples used: {actual_samples}")
    
    # 按EG划分数据集（确保每个EG都有训练/验证/测试样本）
    print("\nSplitting dataset by EG...")
    eg_to_indices = {}
    for idx in orthorhombic_indices:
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
        all_targets.append(sample['cell_params'][:3])  # a, b, c
    all_targets = torch.stack(all_targets)  # (N, 3)
    
    target_stats = {
        'mean': all_targets.mean(dim=0).to(device),  # (3,)
        'std': all_targets.std(dim=0).to(device)     # (3,)
    }
    print(f"Target statistics (train set):")
    print(f"  a: mean={target_stats['mean'][0]:.4f}, std={target_stats['std'][0]:.4f}")
    print(f"  b: mean={target_stats['mean'][1]:.4f}, std={target_stats['std'][1]:.4f}")
    print(f"  c: mean={target_stats['mean'][2]:.4f}, std={target_stats['std'][2]:.4f}")
    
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
    
    # 正交晶系回归器（CNN+Transformer，硬约束：只输出3维参数a, b, c）
    regressor = OrthorhombicRegressor(d_model=256, dropout=0.1)
    regressor.to(device)
    trainable_params = sum(p.numel() for p in regressor.parameters() if p.requires_grad)
    print(f"Orthorhombic regressor parameters (trainable): {trainable_params:,}")
    print(f"  Output dimension: {regressor.num_optimizable} (parameters a, b, c)")
    print(f"  Hard constraint: alpha=beta=gamma=90° (fixed in model)")

    # Uncertainty Weighting（可选，默认关闭使用固定权重 0.3/0.3/0.4）
    uncertainty = None
    if args.use_uncertainty:
        uncertainty = UncertaintyWeights(
            init_sigmas=tuple(args.uw_init_sigmas),
            sigma_min=args.uw_sigma_min,
            sigma_max=args.uw_sigma_max
        ).to(device)
        init_w = args.uw_init_sigmas
        print(f"Inverse UW: enabled (init σ_a={init_w[0]}, σ_b={init_w[1]}, σ_c={init_w[2]}, "
              f"range=[{args.uw_sigma_min}, {args.uw_sigma_max}])")
    else:
        print("Loss weights: FIXED (a=0.30, b=0.30, c=0.40) — no uncertainty weighting")

    # 优化器
    if uncertainty is not None:
        optimizer = optim.AdamW([
            {'params': embedding.parameters(), 'lr': learning_rate * 0.5},
            {'params': regressor.parameters(), 'lr': learning_rate},
            {'params': uncertainty.parameters(), 'lr': learning_rate * args.uw_lr_scale}
        ], weight_decay=weight_decay)
    else:
        optimizer = optim.AdamW([
            {'params': embedding.parameters(), 'lr': learning_rate * 0.5},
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
        checkpoint = load_checkpoint(args.resume, embedding, regressor, optimizer, scheduler, uncertainty)
        if checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
    elif os.path.exists(os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')) and not args.no_resume:
        if args.auto_resume:
            checkpoint_path = os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')
            checkpoint = load_checkpoint(checkpoint_path, embedding, regressor, optimizer, scheduler, uncertainty)
            if checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                best_val_loss = checkpoint['best_val_loss']
        else:
            print("Found existing checkpoint. Use --auto_resume to resume or --no_resume to skip")
    
    # ========== 训练循环 ==========
    print(f"\nStarting orthorhombic regressor training ({max_epochs} epochs)...")
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = OrthorhombicTrainingHistory()
    epoch = start_epoch  # 初始化epoch变量，防止异常处理中引用未定义变量
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            train_loss, embed_grad_norm, regr_grad_norm = train_epoch(
                embedding, regressor, train_loader, device, optimizer, uncertainty, args.max_grad_norm, target_stats
            )
            val_loss, val_mae_a, val_mae_b, val_mae_c, val_rmse_a, val_rmse_b, val_rmse_c, val_r2_a, val_r2_b, val_r2_c = eval_epoch(
                embedding, regressor, val_loader, device, uncertainty, target_stats
            )
            
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            scheduler.step()
            all_lrs = scheduler.get_last_lr()       # [emb_lr, reg_lr, unc_lr]
            current_lr = all_lrs[1]                  # 用 regressor LR 作为代表值存入 history
            
            epoch_time = time.time() - epoch_start_time
            
            history.append(train_loss, val_loss, val_mae_a, val_mae_b, val_mae_c,
                          val_rmse_a, val_rmse_b, val_rmse_c,
                          val_r2_a, val_r2_b, val_r2_c, current_lr, epoch_time)
            
            # 打印进度（每5轮前加空行分隔）
            if (epoch + 1) % 5 == 0 or epoch == 0:
                if epoch > 0:
                    print()  # 每10轮显示前加空行
                print(f"Epoch {epoch+1:4d}/{max_epochs}")
                # LR 打印：兼容 2 组（无 UW）或 3 组（有 UW）
                if len(all_lrs) == 2:
                    lr_str = f"emb={all_lrs[0]:.2e} reg={all_lrs[1]:.2e}"
                else:
                    lr_str = f"emb={all_lrs[0]:.2e} reg={all_lrs[1]:.2e} unc={all_lrs[2]:.2e}"
                print(f"  Time: {epoch_time:6.1f}s | LR: {lr_str}")
                print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
                print(f"  MAE(a): {val_mae_a:.4f} | MAE(b): {val_mae_b:.4f} | MAE(c): {val_mae_c:.4f}")
                print(f"  RMSE(a): {val_rmse_a:.4f} | RMSE(b): {val_rmse_b:.4f} | RMSE(c): {val_rmse_c:.4f}")
                print(f"  R2(a): {val_r2_a:.4f} | R2(b): {val_r2_b:.4f} | R2(c): {val_r2_c:.4f}")
                # Uncertainty weights 日志（仅当启用时打印）
                if uncertainty is not None:
                    sig_a, sig_b, sig_c = uncertainty.get_sigmas()
                    wa, wb, wc = uncertainty.get_effective_weights()
                    print(f"  [InvUW] σ=({sig_a:.3f},{sig_b:.3f},{sig_c:.3f}) | weight=({wa:.3f},{wb:.3f},{wc:.3f})")
            
            # 打印梯度范数（每5轮）
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  [Gradient] Embedding: {embed_grad_norm:.4f} | Regressor: {regr_grad_norm:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                
                # 保存最佳模型权重（embedding + regressor）
                os.makedirs('models_orthorhombic', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_orthorhombic/best_orthorhombic_regressor.pth')
                print(f"  -> Best model saved (val_loss={val_loss:.4f})")
            else:
                # 500轮之后才开始累计早停计数
                if (epoch + 1) >= 500:
                    epochs_without_improvement += 1
            
            # 保存检查点
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir, uncertainty)
            
            # 早停检查（500轮后才启动）
            if use_early_stop and (epoch + 1) >= 500 and epochs_without_improvement >= early_stop_patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                print(f"Best val loss: {best_val_loss:.4f}")
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir, uncertainty)
                os.makedirs('models_orthorhombic', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_orthorhombic/best_orthorhombic_regressor_final.pth')
                print("Saved final model weights")
                break
        else:
            save_checkpoint(max_epochs - 1, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            os.makedirs('models_orthorhombic', exist_ok=True)
            torch.save({
                'embedding_state_dict': embedding.state_dict(),
                'regressor_state_dict': regressor.state_dict(),
            }, 'models_orthorhombic/best_orthorhombic_regressor_final.pth')
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history.save_to_json(os.path.join('./reports_orthorhombic', f'training_history_interrupted_{timestamp}.json'))
        history.plot_losses('./reports_orthorhombic')
        print("Checkpoint and history saved. Training paused.")
        return
    
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history.save_to_json(os.path.join('./reports_orthorhombic', f'training_history_error_{timestamp}.json'))
        history.plot_losses('./reports_orthorhombic')
        print("Error occurred. History and plots saved.")
        return
    
    total_time = time.time() - training_start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    
    print(f"\nOrthorhombic regressor training complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history.save_to_json(os.path.join('./reports_orthorhombic', f'training_history_{timestamp}.json'))
    history.plot_losses('./reports_orthorhombic')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting orthorhombic regressor test evaluation...")
    print("=" * 60)
    
    # 加载最佳模型
    print("Loading best model weights...")
    checkpoint = torch.load('models_orthorhombic/best_orthorhombic_regressor.pth', map_location=device)
    embedding.load_state_dict(checkpoint['embedding_state_dict'])
    regressor.load_state_dict(checkpoint['regressor_state_dict'])
    
    test_results = test_regressor(embedding, regressor, test_loader, device, uncertainty, target_stats)
    test_report = generate_test_report(test_results)
    print(test_report)
    
    # 保存测试报告
    os.makedirs('reports_orthorhombic', exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join('reports_orthorhombic', f'test_orthorhombic_report_{timestamp}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(test_report)
    print(f"\nTest report saved to: {report_path}")
    
    # 保存预测值散点图（a, b, c）
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    param_names = ['a', 'b', 'c']
    for i, name in enumerate(param_names):
        ax = axes[i]
        ax.scatter(test_results['all_target'][:, i], test_results['all_pred_abc'][:, i], alpha=0.5, s=10)
        min_val = min(test_results['all_target'][:, i].min(), test_results['all_pred_abc'][:, i].min())
        max_val = max(test_results['all_target'][:, i].max(), test_results['all_pred_abc'][:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
        ax.set_xlabel(f'True {name} (Angstrom)', fontsize=12)
        ax.set_ylabel(f'Predicted {name} (Angstrom)', fontsize=12)
        r2 = test_results['per_param_metrics'][name]['R²']
        ax.set_title(f'Parameter {name} (R²={r2:.4f})', fontsize=13)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Orthorhombic Regressor: Predicted vs True', fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join('reports_orthorhombic', f'pred_vs_true_{timestamp}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Prediction scatter plot saved to: reports_orthorhombic/pred_vs_true_{timestamp}.png")
    
    print("\nPhase 5 orthorhombic regressor training complete!")


if __name__ == '__main__':
    main()
