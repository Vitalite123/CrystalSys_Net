"""
三方晶系回归器独立训练脚本 - Phase 5
仅训练trigonal晶系的CNN+Transformer回归器

对称性硬约束在模型建立时固化：
- 三方晶系（六方坐标系）只优化参数 a 和 c
- 回归头输出维度 = 2
- 数据在任何时候都不展开为6维
- 训练/验证/测试全程使用2维输出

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
from torch.utils.data import DataLoader, Subset, random_split

import numpy as np
import time
import argparse
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import XRDataset, collate_fn
from src.model import MultiFeatureEmbedding
from src.trigonal_regressor import TrigonalRegressor, count_parameters
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 三方晶系对应的EG编号 (1-101)
TRIGONAL_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'trigonal']
TRIGONAL_EG_INDICES = [eg - 1 for eg in TRIGONAL_EG_NUMS]  # 0-100 索引


class TrigonalTrainingHistory:
    """三方晶系回归器训练历史"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae_a': [],
            'val_mae_c': [],
            'val_rmse_a': [],
            'val_rmse_c': [],
            'val_r2_a': [],
            'val_r2_c': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, val_loss, val_mae_a, val_mae_c, val_rmse_a, val_rmse_c, val_r2_a, val_r2_c, lr, epoch_time):
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['val_mae_a'].append(float(val_mae_a))
        self.history['val_mae_c'].append(float(val_mae_c))
        self.history['val_rmse_a'].append(float(val_rmse_a))
        self.history['val_rmse_c'].append(float(val_rmse_c))
        self.history['val_r2_a'].append(float(val_r2_a))
        self.history['val_r2_c'].append(float(val_r2_c))
        self.history['learning_rate'].append(float(lr))
        self.history['epoch_time'].append(float(epoch_time))
    
    def save_to_json(self, filepath):
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports_trigonal'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Trigonal Regressor Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'trigonal_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # MAE / RMSE 曲线 (a 和 c)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_mae_c'], 'm-', label='MAE(c)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_c'], 'cyan', label='RMSE(c)', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Error (Angstrom)', fontsize=12)
        ax2.set_title('Trigonal Regressor - Parameters a & c', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'trigonal_mae_rmse.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # R² 曲线
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['val_r2_a'], 'g-', label='R²(a)', linewidth=1.5)
        ax3.plot(epochs, self.history['val_r2_c'], 'm-', label='R²(c)', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('R²', fontsize=12)
        ax3.set_title('Trigonal Regressor - R²', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'trigonal_r2.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        # 汇总图
        fig4, axes = plt.subplots(1, 3, figsize=(18, 5))
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Training', linewidth=1)
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Validation', linewidth=1)
        axes[0].set_title('Loss', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_mae_c'], 'm-', label='MAE(c)', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_rmse_c'], 'cyan', label='RMSE(c)', linewidth=1.5)
        axes[1].set_title('Parameters a & c Error', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(epochs, self.history['val_r2_a'], 'g-', label='R²(a)', linewidth=1.5)
        axes[2].plot(epochs, self.history['val_r2_c'], 'm-', label='R²(c)', linewidth=1.5)
        axes[2].set_title('R²', fontsize=12)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        fig4.suptitle('Trigonal Regressor Training Summary', fontsize=14)
        plt.tight_layout()
        fig4.savefig(os.path.join(output_dir, 'trigonal_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        print(f"Trigonal regressor plots saved to: {output_dir}")


def filter_trigonal_samples(dataset):
    """从数据集中筛选trigonal晶系样本"""
    trigonal_indices = []
    for i in range(len(dataset)):
        sample = dataset[i]
        eg_idx = sample['eg_idx'].item()  # 0-100
        eg_num = eg_idx + 1  # 1-101
        if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'trigonal':
            trigonal_indices.append(i)
    return trigonal_indices


def save_checkpoint(epoch, embedding, model, optimizer, scheduler, best_val_loss, checkpoint_dir='checkpoints_trigonal'):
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


# 全局固定归一化因子（基于三方晶系数据统计，与六方晶系相同）
TRIGONAL_NORM_FACTORS = {
    'a_mean': 20.0,   # 三方晶系 a 参数典型均值 (Å)
    'c_mean': 15.0,   # 三方晶系 c 参数典型均值 (Å)
    'vol_mean': 5000.0,  # 体积典型均值 (Å³)
}

def trigonal_loss_fn(pred_ac, target_cell, device):
    """
    三方晶系专属损失函数（六方坐标系）
    只计算参数a和c的损失（MAE为主 + MSE辅助 + Volume约束 + 方差匹配 + 相关性）
    
    改进：
    - 使用动态归一化（基于batch内真实均值），与Hexagonal保持一致
    - 方差匹配使用绝对差值而非比率
    - 增强相关性损失的梯度
    
    Args:
        pred_ac: (B, 2) - 预测的参数 [a, c]
        target_cell: (B, 6) - 真实晶胞参数 [a, b, c, alpha, beta, gamma]
        device: 计算设备
    
    Returns:
        loss: scalar - 组合损失
    """
    target_a = target_cell[:, 0:1]  # (B, 1)
    target_c = target_cell[:, 2:3]  # (B, 1)
    pred_a = pred_ac[:, 0:1]  # (B, 1)
    pred_c = pred_ac[:, 1:2]  # (B, 1)
    
    # 动态归一化因子（基于当前batch真实均值）
    mean_a = torch.mean(target_a) + 1e-8
    mean_c = torch.mean(target_c) + 1e-8
    
    # 体积归一化（基于batch真实体积均值）
    true_vol = (math.sqrt(3) / 2) * (target_a.squeeze(-1) ** 2) * target_c.squeeze(-1)
    mean_vol = torch.mean(true_vol) + 1e-8
    
    # ========== 1. MAE损失（主损失，动态归一化） ==========
    mae_a = torch.mean(torch.abs(pred_a - target_a) / mean_a)
    mae_c = torch.mean(torch.abs(pred_c - target_c) / mean_c)
    mae_loss = 0.5 * mae_a + 0.5 * mae_c
    
    # ========== 2. MSE损失（辅助损失，动态归一化） ==========
    mse_a = torch.mean(((pred_a - target_a) / mean_a) ** 2)
    mse_c = torch.mean(((pred_c - target_c) / mean_c) ** 2)
    mse_loss = 0.5 * mse_a + 0.5 * mse_c
    
    # ========== 3. 体积损失（动态归一化） ==========
    pred_vol = (math.sqrt(3) / 2) * (pred_ac[:, 0] ** 2) * pred_ac[:, 1]
    volume_loss = torch.mean(((pred_vol - true_vol) / mean_vol) ** 2)
    
    # ========== 4. 方差匹配损失（使用标准差差值，而非比率） ==========
    # 使用 unbiased=False 避免 batch_size=1 时 NaN
    pred_a_std = torch.std(pred_a, unbiased=False)
    pred_c_std = torch.std(pred_c, unbiased=False)
    target_a_std = torch.std(target_a, unbiased=False)
    target_c_std = torch.std(target_c, unbiased=False)
    
    # 标准差差值归一化到目标标准差
    std_diff_a = torch.abs(pred_a_std - target_a_std) / (target_a_std + 1e-8)
    std_diff_c = torch.abs(pred_c_std - target_c_std) / (target_c_std + 1e-8)
    variance_loss = std_diff_a + std_diff_c
    
    # ========== 5. 相关性损失（增强梯度） ==========
    def correlation_loss(pred, target):
        if pred.numel() < 2:
            return torch.tensor(0.0, device=device)
        pred_centered = pred - torch.mean(pred)
        target_centered = target - torch.mean(target)
        pred_norm = torch.sqrt(torch.sum(pred_centered ** 2))
        target_norm = torch.sqrt(torch.sum(target_centered ** 2))
        if pred_norm < 1e-8 or target_norm < 1e-8:
            return torch.tensor(0.0, device=device)
        corr = torch.sum(pred_centered * target_centered) / (pred_norm * target_norm)
        corr = torch.clamp(corr, -1.0, 1.0)
        return torch.relu(0.5 - corr) * 2.0  # 当 corr < 0.5 时才有强梯度
    
    corr_loss = 0.5 * correlation_loss(pred_a.squeeze(-1), target_a.squeeze(-1)) + \
                0.5 * correlation_loss(pred_c.squeeze(-1), target_c.squeeze(-1))
    
    # ========== 组合损失 ==========
    # 所有损失项现在都在相近量级 (0-1)
    loss = 0.7 * mae_loss + 0.2 * mse_loss + 0.05 * volume_loss + 0.025 * variance_loss + 0.025 * corr_loss
    
    return loss


def train_epoch(embedding, regressor, dataloader, device, optimizer):
    """训练一个epoch"""
    embedding.train()
    regressor.train()
    
    total_loss = 0.0
    num_samples = 0
    
    for batch in dataloader:
        theta_norm = batch['theta_norm'].to(device)
        intensity_norm = batch['intensity_norm'].to(device)
        fwhm_norm = batch['fwhm_norm'].to(device)
        d_squared_norm = batch['d_squared_norm'].to(device)
        mask = batch['mask'].to(device)
        target_cell = batch['cell_params'].to(device)
        
        batch_size = theta_norm.size(0)
        
        # ========== 数据增强 ==========
        noise_intensity = torch.randn_like(intensity_norm) * 0.02  # std=0.02
        noise_theta = torch.randn_like(theta_norm) * 0.005
        intensity_norm = intensity_norm + noise_intensity * mask
        theta_norm = theta_norm + noise_theta * mask
        
        scale_intensity = torch.empty(batch_size, 1, device=device).uniform_(0.9, 1.1)
        intensity_norm = intensity_norm * scale_intensity
        
        # 特征值嵌入（embedding参与训练）
        x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
        
        # 回归器前向传播（输出2维 [a, c]）
        pred_ac = regressor(x_embed, mask)  # (B, 2)
        
        # 计算损失
        loss = trigonal_loss_fn(pred_ac, target_cell, device)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        all_params = list(embedding.parameters()) + list(regressor.parameters())
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=2.0)
        optimizer.step()
        
        total_loss += loss.item() * batch_size
        num_samples += batch_size
        
        del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
        del target_cell, x_embed, pred_ac, loss
    
    return total_loss / num_samples if num_samples > 0 else 0.0


def eval_epoch(embedding, regressor, dataloader, device):
    """验证一个epoch，返回损失和参数a、c的指标"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_pred_c = []
    all_target_a = []
    all_target_c = []
    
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
            pred_ac = regressor(x_embed, mask)  # (B, 2)
            
            loss = trigonal_loss_fn(pred_ac, target_cell, device)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_ac[:, 0:1].cpu())
            all_pred_c.append(pred_ac[:, 1:2].cpu())
            all_target_a.append(target_cell[:, 0:1].cpu())
            all_target_c.append(target_cell[:, 2:3].cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_ac, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()
    all_pred_c = torch.cat(all_pred_c).numpy()
    all_target_a = torch.cat(all_target_a).numpy()
    all_target_c = torch.cat(all_target_c).numpy()
    
    # 参数a的指标
    mae_a = float(np.mean(np.abs(all_pred_a - all_target_a)))
    rmse_a = float(np.sqrt(np.mean((all_pred_a - all_target_a) ** 2)))
    ss_res_a = np.sum((all_target_a - all_pred_a) ** 2)
    ss_tot_a = np.sum((all_target_a - np.mean(all_target_a)) ** 2)
    r2_a = float(1 - ss_res_a / ss_tot_a) if ss_tot_a > 0 else 0.0
    
    # 参数c的指标
    mae_c = float(np.mean(np.abs(all_pred_c - all_target_c)))
    rmse_c = float(np.sqrt(np.mean((all_pred_c - all_target_c) ** 2)))
    ss_res_c = np.sum((all_target_c - all_pred_c) ** 2)
    ss_tot_c = np.sum((all_target_c - np.mean(all_target_c)) ** 2)
    r2_c = float(1 - ss_res_c / ss_tot_c) if ss_tot_c > 0 else 0.0
    
    return avg_loss, mae_a, mae_c, rmse_a, rmse_c, r2_a, r2_c


def test_regressor(embedding, regressor, dataloader, device):
    """完整测试，输出所有metrics和R²"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_pred_c = []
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
            pred_ac = regressor(x_embed, mask)  # (B, 2)
            
            loss = trigonal_loss_fn(pred_ac, target_cell, device)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_ac[:, 0:1].cpu())
            all_pred_c.append(pred_ac[:, 1:2].cpu())
            all_target.append(target_cell.cpu())
            all_eg_nums.append(eg_idx.cpu() + 1)
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_ac, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()
    all_pred_c = torch.cat(all_pred_c).numpy()
    all_target = torch.cat(all_target).numpy()
    all_eg_nums = torch.cat(all_eg_nums).numpy()
    
    # 三方晶系（六方坐标系）：b=a, c=c, alpha=beta=90°, gamma=120°
    all_pred_6d = np.zeros((len(all_pred_a), 6))
    all_pred_6d[:, 0] = all_pred_a.squeeze(-1)  # a
    all_pred_6d[:, 1] = all_pred_a.squeeze(-1)  # b = a
    all_pred_6d[:, 2] = all_pred_c.squeeze(-1)  # c
    all_pred_6d[:, 3] = 90.0  # alpha
    all_pred_6d[:, 4] = 90.0  # beta
    all_pred_6d[:, 5] = 120.0  # gamma
    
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
    
    # 晶胞体积误差（六方坐标系）
    pred_vol = (np.sqrt(3) / 2) * all_pred_6d[:, 0] * all_pred_6d[:, 1] * all_pred_6d[:, 2]
    true_vol = (np.sqrt(3) / 2) * all_target[:, 0] * all_target[:, 1] * all_target[:, 2]
    vol_errors = np.abs(pred_vol - true_vol)
    mean_vol_error = float(np.mean(vol_errors))
    
    # 每个EG的指标
    eg_metrics = {}
    for eg_num in TRIGONAL_EG_NUMS:
        mask = all_eg_nums == eg_num
        if mask.sum() > 0:
            eg_pred_a = all_pred_a[mask]
            eg_pred_c = all_pred_c[mask]
            eg_target_a = all_target[mask, 0:1]
            eg_target_c = all_target[mask, 2:3]
            
            eg_mae_a = float(np.mean(np.abs(eg_pred_a - eg_target_a)))
            eg_rmse_a = float(np.sqrt(np.mean((eg_pred_a - eg_target_a) ** 2)))
            ss_res_a = np.sum((eg_target_a - eg_pred_a) ** 2)
            ss_tot_a = np.sum((eg_target_a - np.mean(eg_target_a)) ** 2)
            eg_r2_a = float(1 - ss_res_a / ss_tot_a) if ss_tot_a > 0 else 0.0
            
            eg_mae_c = float(np.mean(np.abs(eg_pred_c - eg_target_c)))
            eg_rmse_c = float(np.sqrt(np.mean((eg_pred_c - eg_target_c) ** 2)))
            ss_res_c = np.sum((eg_target_c - eg_pred_c) ** 2)
            ss_tot_c = np.sum((eg_target_c - np.mean(eg_target_c)) ** 2)
            eg_r2_c = float(1 - ss_res_c / ss_tot_c) if ss_tot_c > 0 else 0.0
            
            eg_metrics[eg_num] = {
                'count': int(mask.sum()),
                'MAE_a': eg_mae_a,
                'RMSE_a': eg_rmse_a,
                'R²_a': eg_r2_a,
                'MAE_c': eg_mae_c,
                'RMSE_c': eg_rmse_c,
                'R²_c': eg_r2_c
            }
    
    # 验证对称性约束
    constraint_check = {
        'b_equals_a': np.allclose(all_pred_6d[:, 1], all_pred_6d[:, 0]),
        'alpha_90': np.allclose(all_pred_6d[:, 3], 90.0),
        'beta_90': np.allclose(all_pred_6d[:, 4], 90.0),
        'gamma_120': np.allclose(all_pred_6d[:, 5], 120.0),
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
        'all_pred_c': all_pred_c,
        'all_pred_6d': all_pred_6d,
        'all_target': all_target,
    }
    
    return results


def generate_test_report(results):
    """生成测试报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("TRIGONAL REGRESSOR TEST REPORT (Phase 5)")
    lines.append("Hard constraint: model outputs only parameters a and c (2D)")
    lines.append("Hexagonal setting: a=b, alpha=beta=90°, gamma=120°")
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
    lines.append("Per-EG Metrics (parameters a and c):")
    lines.append("-" * 70)
    lines.append(f"{'EG':<6} {'Count':>6} {'MAE(a)':>10} {'RMSE(a)':>10} {'R²(a)':>10} {'MAE(c)':>10} {'RMSE(c)':>10} {'R²(c)':>10}")
    lines.append("-" * 70)
    for eg_num in TRIGONAL_EG_NUMS:
        if eg_num in results['eg_metrics']:
            m = results['eg_metrics'][eg_num]
            lines.append(f"EG{eg_num:<4} {m['count']:>6} {m['MAE_a']:>10.4f} {m['RMSE_a']:>10.4f} {m['R²_a']:>10.4f} {m['MAE_c']:>10.4f} {m['RMSE_c']:>10.4f} {m['R²_c']:>10.4f}")
    lines.append("-" * 70)
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def main():
    # ========== 显存优化设置 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    parser = argparse.ArgumentParser(description='Trigonal Regressor Training - Phase 5')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_trigonal', help='Checkpoint directory')
    parser.add_argument('--num_samples', type=int, default=None, help='Max total samples to load')
    parser.add_argument('--max_epochs', type=int, default=1000, help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate (regressor uses this, embedding uses 0.3x)')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test ratio')
    parser.add_argument('--auto_resume', action='store_true', help='Auto resume from checkpoint')
    parser.add_argument('--no_resume', action='store_true', help='Do not resume training')
    parser.add_argument('--early_stop_patience', type=int, default=30, help='Early stop patience')
    parser.add_argument('--no_early_stop', action='store_true', help='Disable early stopping')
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
    use_early_stop = not args.no_early_stop  # 是否启用早停
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Phase 5: Trigonal Regressor Only Training (Hexagonal Setting)")
    print(f"Trigonal EG numbers: {TRIGONAL_EG_NUMS}")
    print(f"Number of trigonal EGs: {len(TRIGONAL_EG_NUMS)}")
    print("Hard constraint: a=b, alpha=beta=90°, gamma=120°")
    print("Model output: 2D (parameters a and c only, never expanded to 6D)")
    print(f"Early stopping: {'DISABLED' if not use_early_stop else f'enabled (starts after epoch 500, patience={early_stop_patience}, min_delta={early_stop_min_delta})'}")
    
    # ========== 加载数据集并筛选trigonal样本 ==========
    print("\nLoading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=20)
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # 筛选trigonal样本
    print("Filtering trigonal samples...")
    trigonal_indices = filter_trigonal_samples(full_dataset)
    print(f"Trigonal samples found: {len(trigonal_indices)}")
    
    if len(trigonal_indices) == 0:
        print("ERROR: No trigonal samples found in dataset!")
        return
    
    # 限制样本数
    if args.num_samples is not None and args.num_samples < len(trigonal_indices):
        trigonal_indices = trigonal_indices[:args.num_samples]
        print(f"Limiting to {args.num_samples} trigonal samples")
    
    # 创建trigonal子集
    trigonal_dataset = Subset(full_dataset, trigonal_indices)
    actual_samples = len(trigonal_dataset)
    print(f"Actual trigonal samples used: {actual_samples}")
    
    # 划分数据集
    total_size = len(trigonal_dataset)
    test_size = int(total_size * test_ratio)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size - test_size
    
    print(f"Train: {train_size} | Val: {val_size} | Test: {test_size}")
    
    train_dataset, val_dataset, test_dataset = random_split(
        trigonal_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn)
    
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
    
    # 三方晶系回归器（CNN+Transformer，硬约束：只输出2维参数a和c）
    regressor = TrigonalRegressor(d_model=256, dropout=0.3)
    regressor.to(device)
    trainable_params = sum(p.numel() for p in regressor.parameters() if p.requires_grad)
    print(f"Trigonal regressor parameters (trainable): {trainable_params:,}")
    print(f"  Output dimension: {regressor.num_optimizable} (parameters a and c)")
    print(f"  Hard constraint: b=a, alpha=beta=90°, gamma=120° (fixed in model)")
    
    # 优化器（同时优化embedding和regressor）
    optimizer = optim.AdamW([
        {'params': embedding.parameters(), 'lr': learning_rate * 0.3},  # embedding使用0.3x学习率
        {'params': regressor.parameters(), 'lr': learning_rate}
    ], weight_decay=weight_decay)
    
    # 学习率调度器
    warmup_epochs = 20
    cos_T_max = max(max_epochs - warmup_epochs, 1)
    
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            cos_epoch = epoch - warmup_epochs
            return (1 + math.cos(math.pi * cos_epoch / cos_T_max)) / 2
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    print(f"Scheduler: Warmup({warmup_epochs}) + CosineAnnealing(T_max={cos_T_max})")
    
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
    
    # ========== 数据分布诊断 ==========
    print("\n" + "=" * 60)
    print("Data Distribution Diagnostics")
    print("=" * 60)
    
    # 收集训练集目标值统计
    all_target_a = []
    all_target_c = []
    for batch in train_loader:
        all_target_a.append(batch['cell_params'][:, 0:1])
        all_target_c.append(batch['cell_params'][:, 2:3])
    all_target_a = torch.cat(all_target_a).numpy()
    all_target_c = torch.cat(all_target_c).numpy()
    
    print(f"\nTarget parameter a:")
    print(f"  Min: {all_target_a.min():.4f} | Max: {all_target_a.max():.4f} | Mean: {all_target_a.mean():.4f} | Std: {all_target_a.std():.4f}")
    print(f"  Norm factor: {TRIGONAL_NORM_FACTORS['a_mean']}")
    print(f"  Normalized range: [{all_target_a.min()/TRIGONAL_NORM_FACTORS['a_mean']:.4f}, {all_target_a.max()/TRIGONAL_NORM_FACTORS['a_mean']:.4f}]")
    
    print(f"\nTarget parameter c:")
    print(f"  Min: {all_target_c.min():.4f} | Max: {all_target_c.max():.4f} | Mean: {all_target_c.mean():.4f} | Std: {all_target_c.std():.4f}")
    print(f"  Norm factor: {TRIGONAL_NORM_FACTORS['c_mean']}")
    print(f"  Normalized range: [{all_target_c.min()/TRIGONAL_NORM_FACTORS['c_mean']:.4f}, {all_target_c.max()/TRIGONAL_NORM_FACTORS['c_mean']:.4f}]")
    
    # 测试模型初始输出范围
    embedding.eval()
    regressor.eval()
    with torch.no_grad():
        sample_batch = next(iter(train_loader))
        theta = sample_batch['theta_norm'].to(device)
        intensity = sample_batch['intensity_norm'].to(device)
        fwhm = sample_batch['fwhm_norm'].to(device)
        d_sq = sample_batch['d_squared_norm'].to(device)
        mask = sample_batch['mask'].to(device)
        
        x_embed = embedding(theta, intensity, fwhm, d_sq, mask)
        pred_ac = regressor(x_embed, mask)
    
    print(f"\nModel initial output (first batch, {pred_ac.shape[0]} samples):")
    print(f"  pred_a: Min={pred_ac[:, 0].min().item():.4f} | Max={pred_ac[:, 0].max().item():.4f} | Mean={pred_ac[:, 0].mean().item():.4f} | Std={pred_ac[:, 0].std().item():.4f}")
    print(f"  pred_c: Min={pred_ac[:, 1].min().item():.4f} | Max={pred_ac[:, 1].max().item():.4f} | Mean={pred_ac[:, 1].mean().item():.4f} | Std={pred_ac[:, 1].std().item():.4f}")
    
    # 对比目标值
    target_a_batch = sample_batch['cell_params'][:, 0:1].to(device)
    target_c_batch = sample_batch['cell_params'][:, 2:3].to(device)
    print(f"\n  target_a: Min={target_a_batch.min().item():.4f} | Max={target_a_batch.max().item():.4f} | Mean={target_a_batch.mean().item():.4f}")
    print(f"  target_c: Min={target_c_batch.min().item():.4f} | Max={target_c_batch.max().item():.4f} | Mean={target_c_batch.mean().item():.4f}")
    
    # 梯度诊断
    embedding.train()
    regressor.train()
    x_embed = embedding(theta, intensity, fwhm, d_sq, mask)
    pred_ac = regressor(x_embed, mask)
    loss = trigonal_loss_fn(pred_ac, sample_batch['cell_params'].to(device), device)
    loss.backward()
    
    # 检查回归头梯度
    reg_head_grads = []
    for name, param in regressor.named_parameters():
        if param.grad is not None:
            reg_head_grads.append((name, param.grad.abs().mean().item()))
    
    print(f"\nGradient diagnostics (first backward pass):")
    print(f"  Loss value: {loss.item():.6f}")
    print(f"  Top 5 regressor gradients (by mean abs):")
    for name, grad in sorted(reg_head_grads, key=lambda x: x[1], reverse=True)[:5]:
        print(f"    {name}: {grad:.6f}")
    
    # 检查是否有零梯度
    zero_grad_count = sum(1 for _, g in reg_head_grads if g < 1e-10)
    if zero_grad_count > 0:
        print(f"  WARNING: {zero_grad_count} parameters have near-zero gradients!")
    else:
        print(f"  All regressor parameters have non-zero gradients ✓")
    
    embedding.train()
    regressor.train()
    print("=" * 60)
    
    # ========== 训练循环 ==========
    print(f"\nStarting trigonal regressor training ({max_epochs} epochs)...")
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = TrigonalTrainingHistory()
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            train_loss = train_epoch(embedding, regressor, train_loader, device, optimizer)
            val_loss, val_mae_a, val_mae_c, val_rmse_a, val_rmse_c, val_r2_a, val_r2_c = eval_epoch(embedding, regressor, val_loader, device)
            
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            scheduler.step()
            
            epoch_time = time.time() - epoch_start_time
            lr = optimizer.param_groups[0]['lr']
            
            history.append(train_loss, val_loss, val_mae_a, val_mae_c, val_rmse_a, val_rmse_c, val_r2_a, val_r2_c, lr, epoch_time)
            
            if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                print(f"\nEpoch {epoch+1}/{max_epochs}")
                print(f"Time: {epoch_time:.2f}s | LR: {lr:.6f}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"Val Loss: {val_loss:.4f} | MAE(a): {val_mae_a:.4f} | MAE(c): {val_mae_c:.4f} | R²(a): {val_r2_a:.4f} | R²(c): {val_r2_c:.4f}")
            
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                os.makedirs('models_trigonal', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_trigonal/best_trigonal_regressor.pth')
                epochs_without_improvement = 0
                if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                    print(f"  -> Best model saved to models_trigonal/best_trigonal_regressor.pth (val_loss={val_loss:.4f})")
            else:
                # 前500轮不计数早停，给模型充分学习的时间
                if use_early_stop and (epoch + 1) >= 500:
                    epochs_without_improvement += 1
            
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            
            # 早停检查（500轮后才启动）
            if use_early_stop and (epoch + 1) >= 500 and epochs_without_improvement >= early_stop_patience:
                print(f"\nEarly stopping: {early_stop_patience} epochs without improvement")
                print(f"Best val loss: {best_val_loss:.4f}")
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
                os.makedirs('models_trigonal', exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, 'models_trigonal/best_trigonal_regressor_final.pth')
                print("Saved final model weights")
                break
        else:
            save_checkpoint(max_epochs - 1, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            os.makedirs('models_trigonal', exist_ok=True)
            torch.save({
                'embedding_state_dict': embedding.state_dict(),
                'regressor_state_dict': regressor.state_dict(),
            }, 'models_trigonal/best_trigonal_regressor_final.pth')
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history.save_to_json(os.path.join('./reports_trigonal', f'training_history_interrupted_{timestamp}.json'))
        history.plot_losses('./reports_trigonal')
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
    
    print(f"\nTrigonal regressor training complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history.save_to_json(os.path.join('./reports_trigonal', f'training_history_{timestamp}.json'))
    history.plot_losses('./reports_trigonal')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting trigonal regressor test evaluation...")
    print("=" * 60)
    
    # 加载最佳模型
    print("Loading best model weights...")
    checkpoint = torch.load('models_trigonal/best_trigonal_regressor.pth', map_location=device)
    embedding.load_state_dict(checkpoint['embedding_state_dict'])
    regressor.load_state_dict(checkpoint['regressor_state_dict'])
    
    test_results = test_regressor(embedding, regressor, test_loader, device)
    test_report = generate_test_report(test_results)
    print(test_report)
    
    # 保存测试报告
    os.makedirs('reports_trigonal', exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join('reports_trigonal', f'test_trigonal_report_{timestamp}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(test_report)
    print(f"\nTest report saved to: {report_path}")
    
    # 保存预测值散点图（a 和 c）
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].scatter(test_results['all_target'][:, 0], test_results['all_pred_a'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 0].min(), test_results['all_pred_a'].min())
    max_val = max(test_results['all_target'][:, 0].max(), test_results['all_pred_a'].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[0].set_xlabel('True a (Angstrom)', fontsize=12)
    axes[0].set_ylabel('Predicted a (Angstrom)', fontsize=12)
    r2_a = test_results['per_param_metrics']['a']['R²']
    axes[0].set_title(f'Parameter a (R²={r2_a:.4f})', fontsize=13)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].scatter(test_results['all_target'][:, 2], test_results['all_pred_c'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 2].min(), test_results['all_pred_c'].min())
    max_val = max(test_results['all_target'][:, 2].max(), test_results['all_pred_c'].max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    axes[1].set_xlabel('True c (Angstrom)', fontsize=12)
    axes[1].set_ylabel('Predicted c (Angstrom)', fontsize=12)
    r2_c = test_results['per_param_metrics']['c']['R²']
    axes[1].set_title(f'Parameter c (R²={r2_c:.4f})', fontsize=13)
    axes[1].grid(True, alpha=0.3)
    
    fig.suptitle('Trigonal Regressor: Predicted vs True', fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join('reports_trigonal', f'pred_vs_true_{timestamp}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Prediction scatter plot saved to: reports_trigonal/pred_vs_true_{timestamp}.png")
    
    print("\nPhase 5 trigonal regressor training complete!")


if __name__ == '__main__':
    main()
