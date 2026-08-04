"""
六方晶系回归器独立训练脚本 - Phase 5
仅训练hexagonal晶系的CNN+Transformer回归器

对称性硬约束在模型建立时固化：
- 六方晶系只优化参数 a 和 c
- 回归头输出维度 = 2
- 数据在任何时候都不展开为6维
- 训练/验证/测试全程使用2维输出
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
from src.hexagonal_regressor import HexagonalRegressor, count_parameters
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 六方晶系对应的EG编号 (1-101)
HEXAGONAL_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'hexagonal']
HEXAGONAL_EG_INDICES = [eg - 1 for eg in HEXAGONAL_EG_NUMS]  # 0-100 索引


class HexagonalTrainingHistory:
    """六方晶系回归器训练历史"""
    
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
    
    def plot_losses(self, output_dir='./reports_hexagonal'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Hexagonal Regressor Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'hexagonal_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # MAE / RMSE 曲线 (a 和 c)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_mae_c'], 'm-', label='MAE(c)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_c'], 'cyan', label='RMSE(c)', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Error (Angstrom)', fontsize=12)
        ax2.set_title('Hexagonal Regressor - Parameters a & c', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'hexagonal_mae_rmse.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # R² 曲线
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['val_r2_a'], 'g-', label='R²(a)', linewidth=1.5)
        ax3.plot(epochs, self.history['val_r2_c'], 'm-', label='R²(c)', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('R²', fontsize=12)
        ax3.set_title('Hexagonal Regressor - R²', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'hexagonal_r2.png'), dpi=150, bbox_inches='tight')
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
        
        fig4.suptitle('Hexagonal Regressor Training Summary', fontsize=14)
        plt.tight_layout()
        fig4.savefig(os.path.join(output_dir, 'hexagonal_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        print(f"Hexagonal regressor plots saved to: {output_dir}")


def filter_hexagonal_samples(dataset):
    """从数据集中筛选hexagonal晶系样本"""
    hexagonal_indices = []
    for i in range(len(dataset)):
        sample = dataset[i]
        eg_idx = sample['eg_idx'].item()  # 0-100
        eg_num = eg_idx + 1  # 1-101
        if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'hexagonal':
            hexagonal_indices.append(i)
    return hexagonal_indices


def save_checkpoint(epoch, embedding, model, optimizer, scheduler, best_val_loss, checkpoint_dir='checkpoints_hexagonal'):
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


# 全局固定归一化因子（基于六方晶系数据统计）
HEXAGONAL_NORM_FACTORS = {
    'a_mean': 20.0,   # 六方晶系 a 参数典型均值 (Å)
    'c_mean': 15.0,   # 六方晶系 c 参数典型均值 (Å)
    'vol_mean': 5000.0,  # 体积典型均值 (Å³)
}

def hexagonal_loss_fn(pred_ac, target_cell, device):
    """
    六方晶系专属损失函数
    只计算参数a和c的损失（MAE为主 + MSE辅助 + Volume约束 + 方差匹配 + 相关性）
    
    改进：
    - 使用动态归一化（基于batch内真实均值），与Cubic保持一致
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
    mae_loss = 0.4 * mae_a + 0.6 * mae_c  # 提高c的权重
    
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
        pred_centered = pred - torch.mean(pred)
        target_centered = target - torch.mean(target)
        cov = torch.mean(pred_centered * target_centered)
        pred_std = torch.sqrt(torch.mean(pred_centered ** 2) + 1e-8)
        target_std = torch.sqrt(torch.mean(target_centered ** 2) + 1e-8)
        corr = cov / (pred_std * target_std)
        # clamp 防止数值不稳定
        corr = torch.clamp(corr, -1.0, 1.0)
        return torch.relu(0.5 - corr) * 2.0  # 当 corr < 0.5 时才有强梯度
    
    corr_loss = 0.5 * correlation_loss(pred_a, target_a) + 0.5 * correlation_loss(pred_c, target_c)
    
    # ========== 组合损失 ==========
    # 所有损失项现在都在相近量级 (0-1)
    loss = 0.7 * mae_loss + 0.2 * mse_loss + 0.05 * volume_loss + 0.025 * variance_loss + 0.025 * corr_loss
    
    return loss


def train_epoch(embedding, regressor, dataloader, device, optimizer):
    """训练一个epoch"""
    embedding.train()  # embedding参与训练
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
        # 高斯噪声（对 intensity_norm 和 theta_norm 添加轻微噪声）
        noise_intensity = torch.randn_like(intensity_norm) * 0.02  # std=0.02
        noise_theta = torch.randn_like(theta_norm) * 0.005  # std=0.005
        intensity_norm = intensity_norm + noise_intensity * mask  # 只在有效峰位加噪声
        theta_norm = theta_norm + noise_theta * mask
        
        # 随机缩放 intensity（0.9 ~ 1.1 倍）
        scale_intensity = torch.empty(batch_size, 1, device=device).uniform_(0.9, 1.1)
        intensity_norm = intensity_norm * scale_intensity
        
        # 特征值嵌入（embedding参与训练，不冻结）
        x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
        
        # 回归器前向传播（只输出2维参数 [a, c]）
        pred_ac = regressor(x_embed, mask)  # (B, 2)
        
        # 计算损失
        loss = hexagonal_loss_fn(pred_ac, target_cell, device)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（同时裁剪embedding和regressor的梯度）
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
            
            # 特征值嵌入（验证时不训练）
            x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            pred_ac = regressor(x_embed, mask)  # (B, 2)
            
            loss = hexagonal_loss_fn(pred_ac, target_cell, device)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_ac[:, 0:1].cpu())
            all_pred_c.append(pred_ac[:, 1:2].cpu())
            all_target_a.append(target_cell[:, 0:1].cpu())
            all_target_c.append(target_cell[:, 2:3].cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_ac, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()  # (N, 1)
    all_pred_c = torch.cat(all_pred_c).numpy()  # (N, 1)
    all_target_a = torch.cat(all_target_a).numpy()  # (N, 1)
    all_target_c = torch.cat(all_target_c).numpy()  # (N, 1)
    
    # 计算MAE
    mae_a = float(np.mean(np.abs(all_pred_a - all_target_a)))
    mae_c = float(np.mean(np.abs(all_pred_c - all_target_c)))
    
    # 计算RMSE
    rmse_a = float(np.sqrt(np.mean((all_pred_a - all_target_a) ** 2)))
    rmse_c = float(np.sqrt(np.mean((all_pred_c - all_target_c) ** 2)))
    
    # 计算R²
    def r2_score(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / (ss_tot + 1e-8)
    
    r2_a = r2_score(all_target_a, all_pred_a)
    r2_c = r2_score(all_target_c, all_pred_c)
    
    return avg_loss, mae_a, mae_c, rmse_a, rmse_c, r2_a, r2_c


def evaluate_on_test(embedding, regressor, test_loader, device):
    """在测试集上评估，返回详细指标"""
    embedding.eval()
    regressor.eval()
    
    all_pred_a = []
    all_pred_c = []
    all_target = []
    all_eg_nums = []
    
    with torch.no_grad():
        for batch in test_loader:
            theta_norm = batch['theta_norm'].to(device)
            intensity_norm = batch['intensity_norm'].to(device)
            fwhm_norm = batch['fwhm_norm'].to(device)
            d_squared_norm = batch['d_squared_norm'].to(device)
            mask = batch['mask'].to(device)
            target_cell = batch['cell_params'].to(device)
            eg_idx = batch['eg_idx']
            
            x_embed = embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            pred_ac = regressor(x_embed, mask)  # (B, 2)
            
            all_pred_a.append(pred_ac[:, 0:1].cpu())
            all_pred_c.append(pred_ac[:, 1:2].cpu())
            all_target.append(target_cell.cpu())
            all_eg_nums.append(eg_idx + 1)  # 1-101
    
    all_pred_a = torch.cat(all_pred_a).numpy()  # (N, 1)
    all_pred_c = torch.cat(all_pred_c).numpy()  # (N, 1)
    all_target = torch.cat(all_target).numpy()  # (N, 6)
    all_eg_nums = torch.cat(all_eg_nums).numpy()  # (N,)
    
    # 六方晶系：b=a, alpha=beta=90°, gamma=120°
    # 构建完整的6维预测（仅用于报告，模型内部始终是2维）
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
        r2_val = float(1 - ss_res / (ss_tot + 1e-8))
        
        # MAPE（避免除零）
        mask_nonzero = np.abs(y_true) > 1e-6
        if mask_nonzero.sum() > 0:
            mape_val = float(np.mean(np.abs((y_true[mask_nonzero] - y_pred[mask_nonzero]) / y_true[mask_nonzero])) * 100)
        else:
            mape_val = 0.0
        
        per_param_metrics[name] = {
            'MAE': mae_val,
            'MSE': mse_val,
            'RMSE': rmse_val,
            'R²': r2_val,
            'MAPE(%)': mape_val
        }
    
    # 晶胞体积误差
    # 六方晶系 V = (√3/2) * a² * c
    pred_volumes = (math.sqrt(3) / 2) * (all_pred_a.squeeze(-1) ** 2) * all_pred_c.squeeze(-1)
    true_volumes = (math.sqrt(3) / 2) * (all_target[:, 0] ** 2) * all_target[:, 2]
    vol_errors = np.abs(pred_volumes - true_volumes)
    mean_vol_error = float(np.mean(vol_errors))
    
    # 按EG分组统计
    eg_metrics = {}
    unique_egs = np.unique(all_eg_nums)
    for eg_num in unique_egs:
        eg_mask = all_eg_nums == eg_num
        eg_pred_a = all_pred_a[eg_mask].squeeze(-1)
        eg_true_a = all_target[eg_mask, 0]
        eg_pred_c = all_pred_c[eg_mask].squeeze(-1)
        eg_true_c = all_target[eg_mask, 2]
        
        eg_mae_a = float(np.mean(np.abs(eg_pred_a - eg_true_a)))
        eg_rmse_a = float(np.sqrt(np.mean((eg_pred_a - eg_true_a) ** 2)))
        eg_mae_c = float(np.mean(np.abs(eg_pred_c - eg_true_c)))
        eg_rmse_c = float(np.sqrt(np.mean((eg_pred_c - eg_true_c) ** 2)))
        
        def r2_score(y_true, y_pred):
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            return 1 - ss_res / (ss_tot + 1e-8)
        
        eg_r2_a = r2_score(eg_true_a, eg_pred_a)
        eg_r2_c = r2_score(eg_true_c, eg_pred_c)
        
        eg_metrics[int(eg_num)] = {
            'count': int(eg_mask.sum()),
            'MAE_a': eg_mae_a,
            'RMSE_a': eg_rmse_a,
            'R²_a': eg_r2_a,
            'MAE_c': eg_mae_c,
            'RMSE_c': eg_rmse_c,
            'R²_c': eg_r2_c
        }
    
    # 验证对称性约束是否正确（b=a, alpha=90°, beta=90°, gamma=120°）
    constraint_check = {
        'b_equals_a': np.allclose(all_pred_6d[:, 1], all_pred_6d[:, 0]),
        'alpha_90': np.allclose(all_pred_6d[:, 3], 90.0),
        'beta_90': np.allclose(all_pred_6d[:, 4], 90.0),
        'gamma_120': np.allclose(all_pred_6d[:, 5], 120.0),
    }
    
    results = {
        'num_samples': len(all_pred_a),
        'per_param_metrics': per_param_metrics,
        'mean_volume_error': mean_vol_error,
        'volume_errors': vol_errors,
        'eg_metrics': eg_metrics,
        'constraint_check': constraint_check,
        'all_pred_6d': all_pred_6d,
        'all_target': all_target,
        'all_eg_nums': all_eg_nums
    }
    
    return results


def generate_test_report(test_results, output_dir='./reports_hexagonal'):
    """生成测试报告"""
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = os.path.join(output_dir, 'hexagonal_test_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Hexagonal Regressor Test Report\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Number of test samples: {test_results['num_samples']}\n\n")
        
        # 逐参数指标
        f.write("-" * 40 + "\n")
        f.write("Per-Parameter Metrics:\n")
        f.write("-" * 40 + "\n")
        for name, metrics in test_results['per_param_metrics'].items():
            f.write(f"\n{name}:\n")
            f.write(f"  MAE:   {metrics['MAE']:.4f}\n")
            f.write(f"  MSE:   {metrics['MSE']:.4f}\n")
            f.write(f"  RMSE:  {metrics['RMSE']:.4f}\n")
            f.write(f"  R²:    {metrics['R²']:.4f}\n")
            f.write(f"  MAPE:  {metrics['MAPE(%)']:.2f}%\n")
        
        # 体积误差
        f.write(f"\nMean Volume Error: {test_results['mean_volume_error']:.4f}\n")
        
        # 对称性约束检查
        f.write("\n" + "-" * 40 + "\n")
        f.write("Symmetry Constraint Check:\n")
        f.write("-" * 40 + "\n")
        for constraint, passed in test_results['constraint_check'].items():
            status = "PASS" if passed else "FAIL"
            f.write(f"  {constraint}: {status}\n")
        
        # 按EG分组统计
        f.write("\n" + "-" * 40 + "\n")
        f.write("Per-EG Metrics:\n")
        f.write("-" * 40 + "\n")
        for eg_num, metrics in sorted(test_results['eg_metrics'].items()):
            f.write(f"\nEG{eg_num} ({metrics['count']} samples):\n")
            f.write(f"  MAE(a):   {metrics['MAE_a']:.4f}\n")
            f.write(f"  RMSE(a):  {metrics['RMSE_a']:.4f}\n")
            f.write(f"  R²(a):    {metrics['R²_a']:.4f}\n")
            f.write(f"  MAE(c):   {metrics['MAE_c']:.4f}\n")
            f.write(f"  RMSE(c):  {metrics['RMSE_c']:.4f}\n")
            f.write(f"  R²(c):    {metrics['R²_c']:.4f}\n")
    
    print(f"Test report saved to {report_path}")
    
    # 生成散点图
    all_pred_6d = test_results['all_pred_6d']
    all_target = test_results['all_target']
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 参数 a
    axes[0].scatter(all_target[:, 0], all_pred_6d[:, 0], alpha=0.5, s=10)
    min_a = min(all_target[:, 0].min(), all_pred_6d[:, 0].min())
    max_a = max(all_target[:, 0].max(), all_pred_6d[:, 0].max())
    axes[0].plot([min_a, max_a], [min_a, max_a], 'r--', linewidth=1)
    axes[0].set_xlabel('True a (Angstrom)', fontsize=12)
    axes[0].set_ylabel('Predicted a (Angstrom)', fontsize=12)
    axes[0].set_title(f'Parameter a (R²={test_results["per_param_metrics"]["a"]["R²"]:.4f})', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # 参数 c
    axes[1].scatter(all_target[:, 2], all_pred_6d[:, 2], alpha=0.5, s=10)
    min_c = min(all_target[:, 2].min(), all_pred_6d[:, 2].min())
    max_c = max(all_target[:, 2].max(), all_pred_6d[:, 2].max())
    axes[1].plot([min_c, max_c], [min_c, max_c], 'r--', linewidth=1)
    axes[1].set_xlabel('True c (Angstrom)', fontsize=12)
    axes[1].set_ylabel('Predicted c (Angstrom)', fontsize=12)
    axes[1].set_title(f'Parameter c (R²={test_results["per_param_metrics"]["c"]["R²"]:.4f})', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    scatter_filename = f'hexagonal_scatter_{timestamp}.png'
    fig.savefig(os.path.join(output_dir, scatter_filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Scatter plot saved to {os.path.join(output_dir, scatter_filename)}")


def main():
    parser = argparse.ArgumentParser(description='Train Hexagonal Regressor')
    parser.add_argument('--dataset_path', type=str, default='../data_integration/aligned_peak_cif_complete_updated.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='Base learning rate (regressor uses this, embedding uses 0.3x)')
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--early_stop_patience', type=int, default=30)
    parser.add_argument('--no_early_stop', action='store_true', help='Disable early stopping')
    parser.add_argument('--auto_resume', action='store_true', help='Auto resume from latest checkpoint')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    dataset_path = args.dataset_path
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    max_epochs = args.max_epochs
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    early_stop_patience = args.early_stop_patience
    early_stop_min_delta = 0.001  # 早停阈值
    use_early_stop = not args.no_early_stop  # 是否启用早停
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Phase 5: Hexagonal Regressor Only Training")
    print(f"Hexagonal EG numbers: {HEXAGONAL_EG_NUMS}")
    print(f"Number of hexagonal EGs: {len(HEXAGONAL_EG_NUMS)}")
    print("Hard constraint: a=b, alpha=beta=90°, gamma=120°")
    print("Model output: 2D (parameters a and c only, never expanded to 6D)")
    print(f"Early stopping: {'DISABLED' if not use_early_stop else f'enabled (starts after epoch 500, patience={early_stop_patience}, min_delta={early_stop_min_delta})'}")
    
    # ========== 加载数据集并筛选hexagonal样本 ==========
    print("\nLoading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=20)
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # 筛选hexagonal样本
    print("Filtering hexagonal samples...")
    hexagonal_indices = filter_hexagonal_samples(full_dataset)
    print(f"Hexagonal samples found: {len(hexagonal_indices)}")
    
    if len(hexagonal_indices) == 0:
        print("ERROR: No hexagonal samples found!")
        return
    
    hexagonal_dataset = Subset(full_dataset, hexagonal_indices)
    print(f"Actual hexagonal samples to use: {len(hexagonal_dataset)}")
    
    # 划分训练/验证/测试集
    total_size = len(hexagonal_dataset)
    test_size = int(total_size * test_ratio)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size - test_size
    
    print(f"\nDataset split:")
    print(f"  Train: {train_size}")
    print(f"  Val:   {val_size}")
    print(f"  Test:  {test_size}")
    
    train_dataset, val_dataset, test_dataset = random_split(
        hexagonal_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # ========== 加载MultiFeatureEmbedding ==========
    print("\nInitializing MultiFeatureEmbedding...")
    embedding = MultiFeatureEmbedding(d_model=256, max_peaks=20)
    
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
    # 不冻结embedding，与回归器一起训练
    embedding_params = sum(p.numel() for p in embedding.parameters() if p.requires_grad)
    print(f"Embedding parameters (trainable): {embedding_params:,}")
    
    # 六方晶系回归器（CNN+Transformer，硬约束：只输出2维参数 [a, c]）
    regressor = HexagonalRegressor(d_model=256, dropout=0.3)
    regressor.to(device)
    trainable_params = sum(p.numel() for p in regressor.parameters() if p.requires_grad)
    print(f"Hexagonal regressor parameters (trainable): {trainable_params:,}")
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
            return epoch / warmup_epochs
        else:
            return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / cos_T_max))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    # 自动恢复
    start_epoch = 0
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    history = HexagonalTrainingHistory()
    
    checkpoint_dir = 'checkpoints_hexagonal'
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    
    if args.auto_resume and os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path, embedding, regressor, optimizer, scheduler)
        if checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            print(f"Resumed training from epoch {start_epoch}")
    
    # ========== 训练循环 ==========
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    for epoch in range(start_epoch, max_epochs):
        start_time = time.time()
        
        # 训练
        train_loss = train_epoch(embedding, regressor, train_loader, device, optimizer)
        
        # 验证
        val_loss, val_mae_a, val_mae_c, val_rmse_a, val_rmse_c, val_r2_a, val_r2_c = eval_epoch(
            embedding, regressor, val_loader, device
        )
        
        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        epoch_time = time.time() - start_time
        
        # 记录历史
        history.append(train_loss, val_loss, val_mae_a, val_mae_c, val_rmse_a, val_rmse_c, val_r2_a, val_r2_c, current_lr, epoch_time)
        
        # 打印进度（每10轮前加空行分隔）
        if (epoch + 1) % 10 == 0 or epoch == 0:
            if epoch > 0:
                print()  # 每10轮显示前加空行
            print(f"Epoch {epoch+1:4d}/{max_epochs}")
            print(f"  Time: {epoch_time:6.1f}s | LR: {current_lr:.6f}")
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"  MAE(a): {val_mae_a:.4f} | MAE(c): {val_mae_c:.4f}")
            print(f"  RMSE(a): {val_rmse_a:.4f} | RMSE(c): {val_rmse_c:.4f}")
            print(f"  R2(a): {val_r2_a:.4f} | R2(c): {val_r2_c:.4f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss - early_stop_min_delta:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            
            # 保存最佳模型权重（embedding + regressor）
            os.makedirs('models_hexagonal', exist_ok=True)
            torch.save({
                'embedding_state_dict': embedding.state_dict(),
                'regressor_state_dict': regressor.state_dict(),
            }, 'models_hexagonal/best_hexagonal_regressor.pth')
            if (epoch + 1) % 5 == 0:
                print(f"  -> Best model saved to models_hexagonal/best_hexagonal_regressor.pth (val_loss={val_loss:.4f})")
        else:
            # 前500轮不计数早停，给模型充分学习的时间
            if use_early_stop and epoch + 1 >= 500:
                epochs_without_improvement += 1
        
        # 保存检查点
        if (epoch + 1) % 5 == 0:
            save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, checkpoint_dir)
        
        # 早停检查（500轮后才启动）
        if use_early_stop and epoch + 1 >= 500 and epochs_without_improvement >= early_stop_patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            print(f"Best val loss: {best_val_loss:.4f}")
            break
    
    # ========== 保存最终模型 ==========
    os.makedirs('models_hexagonal', exist_ok=True)
    torch.save({
        'embedding_state_dict': embedding.state_dict(),
        'regressor_state_dict': regressor.state_dict(),
    }, 'models_hexagonal/best_hexagonal_regressor_final.pth')
    print(f"\nFinal model saved to models_hexagonal/best_hexagonal_regressor_final.pth")
    
    # ========== 保存训练历史 ==========
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history.save_to_json(f'reports_hexagonal/training_history_{timestamp}.json')
    history.plot_losses('reports_hexagonal')
    print(f"\nTraining history saved to reports_hexagonal/")
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    print("=" * 60)
    
    # 加载最佳模型
    best_model_path = 'models_hexagonal/best_hexagonal_regressor.pth'
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        embedding.load_state_dict(checkpoint['embedding_state_dict'])
        regressor.load_state_dict(checkpoint['regressor_state_dict'])
        print(f"Loaded best model from {best_model_path}")
    
    test_results = evaluate_on_test(embedding, regressor, test_loader, device)
    generate_test_report(test_results, 'reports_hexagonal')
    
    # 打印测试摘要
    print("\n" + "=" * 60)
    print("Test Results Summary:")
    print("=" * 60)
    print(f"Number of test samples: {test_results['num_samples']}")
    print("\nPer-Parameter Metrics:")
    for name, metrics in test_results['per_param_metrics'].items():
        print(f"  {name}: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, R²={metrics['R²']:.4f}")
    
    print("\nSymmetry Constraint Check:")
    for constraint, passed in test_results['constraint_check'].items():
        status = "PASS" if passed else "FAIL"
        print(f"  {constraint}: {status}")
    
    print(f"\nMean Volume Error: {test_results['mean_volume_error']:.4f}")
    print("\nDone!")


if __name__ == '__main__':
    main()
