"""
立方晶系回归器独立训练脚本 - Phase 5
仅训练cubic晶系的CNN+Transformer回归器

对称性硬约束在模型建立时固化：
- 立方晶系只优化参数 a
- 回归头输出维度 = 1
- 数据在任何时候都不展开为6维
- 训练/验证/测试全程使用1维输出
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
from src.cubic_regressor import CubicRegressor, count_parameters
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 立方晶系对应的EG编号 (1-101)
CUBIC_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'cubic']
CUBIC_EG_INDICES = [eg - 1 for eg in CUBIC_EG_NUMS]  # 0-100 索引


class CubicTrainingHistory:
    """立方晶系回归器训练历史"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae_a': [],
            'val_rmse_a': [],
            'val_r2_a': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, val_loss, val_mae_a, val_rmse_a, val_r2_a, lr, epoch_time):
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['val_mae_a'].append(float(val_mae_a))
        self.history['val_rmse_a'].append(float(val_rmse_a))
        self.history['val_r2_a'].append(float(val_r2_a))
        self.history['learning_rate'].append(float(lr))
        self.history['epoch_time'].append(float(epoch_time))
    
    def save_to_json(self, filepath):
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports_cubic'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 使用系统默认字体
        
        # 损失曲线
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Cubic Regressor Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'cubic_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # MAE / RMSE 曲线
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        ax2.plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Error (Angstrom)', fontsize=12)
        ax2.set_title('Cubic Regressor - Parameter a', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'cubic_mae_rmse.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # R² 曲线
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(epochs, self.history['val_r2_a'], 'b-', linewidth=1.5)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('R²', fontsize=12)
        ax3.set_title('Cubic Regressor - R²(a)', fontsize=14)
        ax3.grid(True, alpha=0.3)
        fig3.savefig(os.path.join(output_dir, 'cubic_r2.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        # 汇总图
        fig4, axes = plt.subplots(1, 3, figsize=(18, 5))
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Training', linewidth=1)
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Validation', linewidth=1)
        axes[0].set_title('Loss', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(epochs, self.history['val_mae_a'], 'g-', label='MAE(a)', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_rmse_a'], 'orange', label='RMSE(a)', linewidth=1.5)
        axes[1].set_title('Parameter a Error', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(epochs, self.history['val_r2_a'], 'b-', linewidth=1.5)
        axes[2].set_title('R²(a)', fontsize=12)
        axes[2].grid(True, alpha=0.3)
        
        fig4.suptitle('Cubic Regressor Training Summary', fontsize=14)
        plt.tight_layout()
        fig4.savefig(os.path.join(output_dir, 'cubic_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig4)
        
        print(f"Cubic regressor plots saved to: {output_dir}")


def filter_cubic_samples(dataset):
    """从数据集中筛选cubic晶系样本"""
    cubic_indices = []
    for i in range(len(dataset)):
        sample = dataset[i]
        eg_idx = sample['eg_idx'].item()  # 0-100
        eg_num = eg_idx + 1  # 1-101
        if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'cubic':
            cubic_indices.append(i)
    return cubic_indices


def save_checkpoint(epoch, embedding, model, optimizer, scheduler, best_val_loss, checkpoint_dir='checkpoints_cubic'):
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


def cubic_loss_fn(pred_a, target_cell, device, cfg=None):
    """
    立方晶系专属损失函数
    只计算参数a的损失（MAE为主 + MSE辅助 + Volume约束 + 方差匹配 + 相关性）

    改进：
    - 所有损失项归一化到相近量级
    - 方差匹配使用标准差差值，而非比率
    - 增强相关性损失的梯度

    Args:
        pred_a: (B, 1) - 预测的参数a
        target_cell: (B, 6) - 真实晶胞参数 [a, b, c, alpha, beta, gamma]
        device: 计算设备
        cfg: 配置字典（可选，用于获取损失权重）

    Returns:
        loss: scalar - 组合损失
    """
    target_a = target_cell[:, 0:1]  # (B, 1)
    pred_a = pred_a  # (B, 1)

    # ========== 1. MAE损失（主损失，归一化到目标均值量级） ==========
    mean_a = torch.mean(target_a) + 1e-8
    mae_loss = torch.mean(torch.abs(pred_a - target_a) / mean_a)

    # ========== 2. MSE损失（辅助损失，归一化） ==========
    mse_loss = torch.mean(((pred_a - target_a) / mean_a) ** 2)

    # ========== 3. 体积损失（立方晶系 V = a³，归一化） ==========
    pred_vol = pred_a.squeeze(-1) ** 3
    true_vol = target_a.squeeze(-1) ** 3
    mean_vol = torch.mean(true_vol) + 1e-8
    volume_loss = torch.mean(((pred_vol - true_vol) / mean_vol) ** 2)

    # ========== 4. 方差匹配损失（使用标准差差值，而非比率） ==========
    # 使用 unbiased=False 避免 batch_size=1 时 NaN
    pred_a_std = torch.std(pred_a, unbiased=False)
    target_a_std = torch.std(target_a, unbiased=False)
    std_diff_a = torch.abs(pred_a_std - target_a_std) / (target_a_std + 1e-8)
    variance_loss = std_diff_a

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

    corr_loss = correlation_loss(pred_a, target_a)

    # ========== 组合损失 ==========
    # 使用配置中的权重，或使用默认值
    if cfg is not None:
        w = cfg['loss_weights']
    else:
        w = {'mae': 0.5, 'mse': 0.2, 'volume': 0.1, 'variance': 0.1, 'correlation': 0.1}
    
    loss = w['mae'] * mae_loss + w['mse'] * mse_loss + w['volume'] * volume_loss + w['variance'] * variance_loss + w['correlation'] * corr_loss

    return loss


def train_epoch(embedding, regressor, dataloader, device, optimizer, cfg):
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
        
        # 回归器前向传播（只输出1维参数a）
        pred_a = regressor(x_embed, mask)  # (B, 1)
        
        # 计算损失
        loss = cubic_loss_fn(pred_a, target_cell, device, cfg)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（同时裁剪embedding和regressor的梯度）
        all_params = list(embedding.parameters()) + list(regressor.parameters())
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=cfg['gradient']['max_norm'])
        optimizer.step()
        
        total_loss += loss.item() * batch_size
        num_samples += batch_size
        
        del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
        del target_cell, x_embed, pred_a, loss
    
    return total_loss / num_samples if num_samples > 0 else 0.0


def eval_epoch(embedding, regressor, dataloader, device, cfg):
    """验证一个epoch，返回损失和参数a的指标"""
    embedding.eval()  # 验证时设为eval模式
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
    all_target_a = []
    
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
            pred_a = regressor(x_embed, mask)  # (B, 1)
            
            loss = cubic_loss_fn(pred_a, target_cell, device, cfg)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_a.cpu())
            all_target_a.append(target_cell[:, 0:1].cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_a, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()  # (N, 1)
    all_target_a = torch.cat(all_target_a).numpy()  # (N, 1)
    
    # 参数a的指标
    mae_a = float(np.mean(np.abs(all_pred_a - all_target_a)))
    rmse_a = float(np.sqrt(np.mean((all_pred_a - all_target_a) ** 2)))
    ss_res = np.sum((all_target_a - all_pred_a) ** 2)
    ss_tot = np.sum((all_target_a - np.mean(all_target_a)) ** 2)
    r2_a = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return avg_loss, mae_a, rmse_a, r2_a


def test_regressor(embedding, regressor, dataloader, device, cfg):
    """完整测试，输出所有metrics和R²"""
    embedding.eval()
    regressor.eval()
    
    total_loss = 0.0
    num_samples = 0
    
    all_pred_a = []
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
            pred_a = regressor(x_embed, mask)  # (B, 1)
            
            loss = cubic_loss_fn(pred_a, target_cell, device, cfg)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            all_pred_a.append(pred_a.cpu())
            all_target.append(target_cell.cpu())
            all_eg_nums.append(eg_idx.cpu() + 1)  # 1-101
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_cell, x_embed, pred_a, loss
    
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    
    all_pred_a = torch.cat(all_pred_a).numpy()  # (N, 1)
    all_target = torch.cat(all_target).numpy()  # (N, 6)
    all_eg_nums = torch.cat(all_eg_nums).numpy()  # (N,)
    
    # 立方晶系：b=a, c=a, alpha=beta=gamma=90°
    # 构建完整的6维预测（仅用于报告，模型内部始终是1维）
    all_pred_6d = np.zeros((len(all_pred_a), 6))
    all_pred_6d[:, 0] = all_pred_a.squeeze(-1)  # a
    all_pred_6d[:, 1] = all_pred_a.squeeze(-1)  # b = a
    all_pred_6d[:, 2] = all_pred_a.squeeze(-1)  # c = a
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
    for eg_num in CUBIC_EG_NUMS:
        mask = all_eg_nums == eg_num
        if mask.sum() > 0:
            eg_pred_a = all_pred_a[mask]
            eg_target_a = all_target[mask, 0:1]
            eg_mae = float(np.mean(np.abs(eg_pred_a - eg_target_a)))
            eg_rmse = float(np.sqrt(np.mean((eg_pred_a - eg_target_a) ** 2)))
            ss_res = np.sum((eg_target_a - eg_pred_a) ** 2)
            ss_tot = np.sum((eg_target_a - np.mean(eg_target_a)) ** 2)
            eg_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            eg_metrics[eg_num] = {
                'count': int(mask.sum()),
                'MAE_a': eg_mae,
                'RMSE_a': eg_rmse,
                'R²_a': eg_r2
            }
    
    # 验证对称性约束是否正确（b=a, c=a, 角度=90°）
    constraint_check = {
        'b_equals_a': np.allclose(all_pred_6d[:, 1], all_pred_6d[:, 0]),
        'c_equals_a': np.allclose(all_pred_6d[:, 2], all_pred_6d[:, 0]),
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
        'all_pred_a': all_pred_a,
        'all_pred_6d': all_pred_6d,
        'all_target': all_target,
    }
    
    return results


def generate_test_report(results):
    """生成测试报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("CUBIC REGRESSOR TEST REPORT (Phase 5)")
    lines.append("Hard constraint: model outputs only parameter a (1D)")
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
    lines.append("Per-EG Metrics (parameter a):")
    lines.append("-" * 50)
    lines.append(f"{'EG':<6} {'Count':>6} {'MAE(a)':>10} {'RMSE(a)':>10} {'R²(a)':>10}")
    lines.append("-" * 50)
    for eg_num in CUBIC_EG_NUMS:
        if eg_num in results['eg_metrics']:
            m = results['eg_metrics'][eg_num]
            lines.append(f"EG{eg_num:<4} {m['count']:>6} {m['MAE_a']:>10.4f} {m['RMSE_a']:>10.4f} {m['R²_a']:>10.4f}")
    lines.append("-" * 50)
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


# ============================================================
# Cubic Regressor 默认参数配置
# ============================================================
CUBIC_REGRESSOR_CONFIG = {
    # 训练超参数
    'training': {
        'max_epochs': 200,
        'batch_size': 32,
        'learning_rate': 1e-4,          # regressor主学习率
        'embedding_lr_factor': 0.3,     # embedding学习率因子 (lr * 0.3)
        'weight_decay': 1e-3,
        'val_ratio': 0.1,
        'test_ratio': 0.1,
    },
    
    # 学习率调度器
    'scheduler': {
        'warmup_epochs': 20,
        'type': 'cosine',               # warmup + cosine annealing
    },
    
    # 早停机制
    'early_stopping': {
        'enabled': False,               # 是否启用早停
        'patience': 30,
        'min_delta': 0.001,
        'start_after_epoch': 200,       # 200轮后才启动早停
    },
    
    # 模型架构参数
    'model': {
        'd_model': 256,
        'dropout': 0.3,
        'max_peaks': 20,
        'embedding_dropout': 0.1,
    },
    
    # 损失函数权重
    'loss_weights': {
        'mae': 0.7,
        'mse': 0.2,
        'volume': 0.05,
        'variance': 0.025,
        'correlation': 0.025,
    },
    
    # 梯度裁剪
    'gradient': {
        'max_norm': 1.0,
    },
    
    # 数据路径
    'data': {
        'dataset_path': r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv',
        'embedding_weights': 'models/embedding_params.pth',
    },
    
    # 保存路径
    'paths': {
        'checkpoint_dir': 'checkpoints_cubic',
        'model_dir': 'models_cubic',
        'best_model': 'models_cubic/best_cubic_regressor.pth',
    },
}


def main():
    # ========== 显存优化设置 ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # 使用集中配置
    cfg = CUBIC_REGRESSOR_CONFIG
    
    parser = argparse.ArgumentParser(description='Cubic Regressor Training - Phase 5')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default=cfg['paths']['checkpoint_dir'], help='Checkpoint directory')
    parser.add_argument('--num_samples', type=int, default=None, help='Max total samples to load')
    parser.add_argument('--max_epochs', type=int, default=cfg['training']['max_epochs'], help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=cfg['training']['batch_size'], help='Batch size')
    parser.add_argument('--lr', type=float, default=cfg['training']['learning_rate'], help='Learning rate (regressor uses this, embedding uses 0.3x)')
    parser.add_argument('--weight_decay', type=float, default=cfg['training']['weight_decay'], help='Weight decay')
    parser.add_argument('--val_ratio', type=float, default=cfg['training']['val_ratio'], help='Validation ratio')
    parser.add_argument('--test_ratio', type=float, default=cfg['training']['test_ratio'], help='Test ratio')
    parser.add_argument('--auto_resume', action='store_true', help='Auto resume from checkpoint')
    parser.add_argument('--no_resume', action='store_true', help='Do not resume training')
    parser.add_argument('--early_stop_patience', type=int, default=cfg['early_stopping']['patience'], help='Early stop patience')
    parser.add_argument('--no_early_stop', action='store_true', help='Disable early stopping mechanism')
    args = parser.parse_args()
    
    # Configuration
    dataset_path = cfg['data']['dataset_path']
    batch_size = args.batch_size
    max_epochs = args.max_epochs
    learning_rate = args.lr
    weight_decay = args.weight_decay
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    early_stop_patience = args.early_stop_patience
    early_stop_min_delta = cfg['early_stopping']['min_delta']
    use_early_stopping = cfg['early_stopping']['enabled'] and not args.no_early_stop
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 打印配置信息
    print("\n" + "=" * 60)
    print("CUBIC REGRESSOR CONFIGURATION")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"\n[Training]")
    print(f"  Max epochs:       {max_epochs}")
    print(f"  Batch size:       {batch_size}")
    print(f"  Learning rate:    {learning_rate}")
    print(f"  Embedding LR:     {learning_rate * cfg['training']['embedding_lr_factor']}")
    print(f"  Weight decay:     {weight_decay}")
    print(f"  Val ratio:        {val_ratio}")
    print(f"  Test ratio:       {test_ratio}")
    print(f"\n[Scheduler]")
    print(f"  Type:             {cfg['scheduler']['type']}")
    print(f"  Warmup epochs:    {cfg['scheduler']['warmup_epochs']}")
    print(f"\n[Early Stopping]")
    print(f"  Enabled:          {use_early_stopping}")
    if use_early_stopping:
        print(f"  Patience:         {early_stop_patience}")
        print(f"  Min delta:        {early_stop_min_delta}")
        print(f"  Start after:      epoch {cfg['early_stopping']['start_after_epoch']}")
    else:
        print(f"  (Disabled)")
    print(f"\n[Model]")
    print(f"  d_model:          {cfg['model']['d_model']}")
    print(f"  Dropout:          {cfg['model']['dropout']}")
    print(f"  Max peaks:        {cfg['model']['max_peaks']}")
    print(f"  Embedding drop:   {cfg['model']['embedding_dropout']}")
    print(f"\n[Loss Weights]")
    for k, v in cfg['loss_weights'].items():
        print(f"  {k:<15} {v}")
    print(f"\n[Gradient]")
    print(f"  Max norm:         {cfg['gradient']['max_norm']}")
    print("=" * 60)
    
    print("\nPhase 5: Cubic Regressor Only Training")
    print(f"Cubic EG numbers: {CUBIC_EG_NUMS}")
    print(f"Number of cubic EGs: {len(CUBIC_EG_NUMS)}")
    print("Hard constraint: a=b=c, alpha=beta=gamma=90°")
    print("Model output: 1D (parameter a only, never expanded to 6D)")
    if use_early_stopping:
        print(f"Early stopping: patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    else:
        print(f"Early stopping: Disabled")
    
    # ========== 加载数据集并筛选cubic样本 ==========
    print("\nLoading dataset...")
    full_dataset = XRDataset(dataset_path, max_peaks=cfg['model']['max_peaks'])
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # 筛选cubic样本
    print("Filtering cubic samples...")
    cubic_indices = filter_cubic_samples(full_dataset)
    print(f"Cubic samples found: {len(cubic_indices)}")
    
    if len(cubic_indices) == 0:
        print("ERROR: No cubic samples found in dataset!")
        return
    
    # 限制样本数
    if args.num_samples is not None and args.num_samples < len(cubic_indices):
        cubic_indices = cubic_indices[:args.num_samples]
        print(f"Limiting to {args.num_samples} cubic samples")
    
    # 创建cubic子集
    cubic_dataset = Subset(full_dataset, cubic_indices)
    actual_samples = len(cubic_dataset)
    print(f"Actual cubic samples used: {actual_samples}")
    
    # 划分数据集
    total_size = len(cubic_dataset)
    test_size = int(total_size * test_ratio)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size - test_size
    
    print(f"Train: {train_size} | Val: {val_size} | Test: {test_size}")
    
    train_dataset, val_dataset, test_dataset = random_split(
        cubic_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn)
    
    # ========== 创建模型 ==========
    print("\nCreating models...")
    
    # 特征值嵌入（与回归器同时训练）
    embedding = MultiFeatureEmbedding(
        d_model=cfg['model']['d_model'],
        max_peaks=cfg['model']['max_peaks'],
        dropout=cfg['model']['embedding_dropout']
    )
    
    # 加载预训练 embedding 参数（来自分类器最佳模型）
    embedding_weights_path = cfg['data']['embedding_weights']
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
    
    # 立方晶系回归器（CNN+Transformer，硬约束：只输出1维参数a）
    regressor = CubicRegressor(
        d_model=cfg['model']['d_model'],
        dropout=cfg['model']['dropout']
    )
    regressor.to(device)
    trainable_params = sum(p.numel() for p in regressor.parameters() if p.requires_grad)
    print(f"Cubic regressor parameters (trainable): {trainable_params:,}")
    print(f"  Output dimension: {regressor.num_optimizable} (only parameter a)")
    print(f"  Hard constraint: b=a, c=a, alpha=beta=gamma=90° (fixed in model)")
    
    # 优化器（同时优化embedding和regressor）
    optimizer = optim.AdamW([
        {'params': embedding.parameters(), 'lr': learning_rate * cfg['training']['embedding_lr_factor']},
        {'params': regressor.parameters(), 'lr': learning_rate}
    ], weight_decay=weight_decay)
    
    # 学习率调度器
    warmup_epochs = cfg['scheduler']['warmup_epochs']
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
    
    # ========== 训练循环 ==========
    print(f"\nStarting cubic regressor training ({max_epochs} epochs)...")
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = CubicTrainingHistory()
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            train_loss = train_epoch(embedding, regressor, train_loader, device, optimizer, cfg)
            val_loss, val_mae_a, val_rmse_a, val_r2_a = eval_epoch(embedding, regressor, val_loader, device, cfg)
            
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            scheduler.step()
            
            epoch_time = time.time() - epoch_start_time
            lr = optimizer.param_groups[0]['lr']
            
            history.append(train_loss, val_loss, val_mae_a, val_rmse_a, val_r2_a, lr, epoch_time)
            
            if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                print(f"\nEpoch {epoch+1}/{max_epochs}")
                print(f"Time: {epoch_time:.2f}s | LR: {lr:.6f}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"Val Loss: {val_loss:.4f} | MAE(a): {val_mae_a:.4f} | RMSE(a): {val_rmse_a:.4f} | R²(a): {val_r2_a:.4f}")
            
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                os.makedirs(cfg['paths']['model_dir'], exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, cfg['paths']['best_model'])
                epochs_without_improvement = 0
                if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                    print(f"Saved best model to {cfg['paths']['best_model']}")
            else:
                # 早停机制启用且200轮之后才开始累计早停计数
                if use_early_stopping and (epoch + 1) >= cfg['early_stopping']['start_after_epoch']:
                    epochs_without_improvement += 1
            
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            
            # 早停检查
            if use_early_stopping and (epoch + 1) >= cfg['early_stopping']['start_after_epoch'] and epochs_without_improvement >= early_stop_patience:
                print(f"\nEarly stopping: {early_stop_patience} epochs without improvement")
                print(f"Best val loss: {best_val_loss:.4f}")
                save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
                os.makedirs(cfg['paths']['model_dir'], exist_ok=True)
                torch.save({
                    'embedding_state_dict': embedding.state_dict(),
                    'regressor_state_dict': regressor.state_dict(),
                }, os.path.join(cfg['paths']['model_dir'], 'best_cubic_regressor_final.pth'))
                print("Saved final model weights")
                break
        else:
            save_checkpoint(max_epochs - 1, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
            os.makedirs(cfg['paths']['model_dir'], exist_ok=True)
            torch.save({
                'embedding_state_dict': embedding.state_dict(),
                'regressor_state_dict': regressor.state_dict(),
            }, os.path.join(cfg['paths']['model_dir'], 'best_cubic_regressor_final.pth'))
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, embedding, regressor, optimizer, scheduler, best_val_loss, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history.save_to_json(os.path.join('./reports_cubic', f'training_history_interrupted_{timestamp}.json'))
        history.plot_losses('./reports_cubic')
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
    
    print(f"\nCubic regressor training complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history.save_to_json(os.path.join('./reports_cubic', f'training_history_{timestamp}.json'))
    history.plot_losses('./reports_cubic')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting cubic regressor test evaluation...")
    print("=" * 60)
    
    # 加载最佳模型
    print("Loading best model weights...")
    checkpoint = torch.load(cfg['paths']['best_model'], map_location=device)
    embedding.load_state_dict(checkpoint['embedding_state_dict'])
    regressor.load_state_dict(checkpoint['regressor_state_dict'])
    
    test_results = test_regressor(embedding, regressor, test_loader, device, cfg)
    test_report = generate_test_report(test_results)
    print(test_report)
    
    # 保存测试报告
    os.makedirs('reports_cubic', exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join('reports_cubic', f'test_cubic_report_{timestamp}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(test_report)
    print(f"\nTest report saved to: {report_path}")
    
    # 保存预测值散点图（只画参数a）
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(test_results['all_target'][:, 0], test_results['all_pred_a'].squeeze(-1), alpha=0.5, s=10)
    min_val = min(test_results['all_target'][:, 0].min(), test_results['all_pred_a'].min())
    max_val = max(test_results['all_target'][:, 0].max(), test_results['all_pred_a'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    ax.set_xlabel('True a (Angstrom)', fontsize=12)
    ax.set_ylabel('Predicted a (Angstrom)', fontsize=12)
    r2 = test_results['per_param_metrics']['a']['R²']
    ax.set_title(f'Parameter a (R²={r2:.4f})', fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.suptitle('Cubic Regressor: Predicted vs True', fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join('reports_cubic', f'pred_vs_true_{timestamp}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Prediction scatter plot saved to: reports_cubic/pred_vs_true_{timestamp}.png")
    
    print("\nPhase 5 cubic regressor training complete!")


if __name__ == '__main__':
    main()
