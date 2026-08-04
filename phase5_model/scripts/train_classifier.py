"""
Training script - Phase 5: Classifier Only
仅训练、验证、测试分类器，不激活任何回归器
所有功能和流程与train.py相同，包括训练历史和结果报告
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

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
from src.losses import ClassificationLoss
from src.crystal_system_constraint import CRYSTAL_SYSTEM_NAMES


class ClassifierTrainingHistory:
    """分类器训练历史记录"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_acc': [],
            'val_top5_acc': [],
            'val_top10_acc': [],
            'learning_rate': [],
            'epoch_time': []
        }
    
    def append(self, train_loss, val_loss, val_acc, val_top5_acc, val_top10_acc, lr, epoch_time):
        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
        self.history['val_top5_acc'].append(val_top5_acc)
        self.history['val_top10_acc'].append(val_top10_acc)
        self.history['learning_rate'].append(lr)
        self.history['epoch_time'].append(epoch_time)
    
    def save_to_json(self, filepath):
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_losses(self, output_dir='./reports_cls'):
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 分类损失
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=1.5)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=1.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Classification Loss', fontsize=12)
        ax1.set_title('Classification Loss', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(os.path.join(output_dir, 'cls_loss.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # 准确率
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(epochs, self.history['val_acc'], 'g-', label='Top-1', linewidth=1.5)
        ax2.plot(epochs, self.history['val_top5_acc'], 'b-', label='Top-5', linewidth=1.5)
        ax2.plot(epochs, self.history['val_top10_acc'], 'orange', label='Top-10', linewidth=1.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Validation Accuracy', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(os.path.join(output_dir, 'cls_accuracy.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # 汇总图
        fig3, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Training', linewidth=1)
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Validation', linewidth=1)
        axes[0].set_title('Classification Loss', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(epochs, self.history['val_acc'], 'g-', label='Top-1', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_top5_acc'], 'b-', label='Top-5', linewidth=1.5)
        axes[1].plot(epochs, self.history['val_top10_acc'], 'orange', label='Top-10', linewidth=1.5)
        axes[1].set_title('Validation Accuracy', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        fig3.suptitle('Classifier Training Summary (Phase 5)', fontsize=14)
        plt.tight_layout()
        fig3.savefig(os.path.join(output_dir, 'cls_training_summary.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        print(f"Classifier loss curves saved to: {output_dir}")


def save_checkpoint(epoch, classifier, optimizer, scheduler, 
                   best_val_loss, best_val_acc, checkpoint_dir='checkpoints_cls'):
    """保存分类器检查点"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'classifier_state_dict': classifier.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_val_loss': best_val_loss,
        'best_val_acc': best_val_acc,
        'timestamp': time.strftime('%Y-%m-%d_%H-%M-%S')
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(checkpoint_path, classifier, optimizer=None, scheduler=None):
    """加载分类器检查点"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    
    if optimizer and checkpoint.get('optimizer_state_dict'):
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Resumed from {checkpoint_path}")
    print(f"Resumed to epoch {checkpoint['epoch']}")
    print(f"Best val loss: {checkpoint['best_val_loss']:.4f}")
    print(f"Best val accuracy: {checkpoint['best_val_acc']:.4f}")
    
    return checkpoint


def train_epoch(classifier, dataloader, cls_loss_fn, optimizer, device):
    """训练一个epoch - 仅分类器"""
    classifier.train()
    
    total_loss = 0.0
    
    for batch in dataloader:
        theta_norm = batch['theta_norm'].to(device)
        intensity_norm = batch['intensity_norm'].to(device)
        fwhm_norm = batch['fwhm_norm'].to(device)
        d_squared_norm = batch['d_squared_norm'].to(device)
        mask = batch['mask'].to(device)
        target_eg = batch['eg_idx'].to(device)
        
        batch_size = theta_norm.size(0)
        
        # 分类器前向传播
        x_embed = classifier.embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
        x_cnn = classifier.cnn(x_embed)
        x_transformer = classifier.transformer(x_cnn, mask)
        pred_eg = classifier.classifier(x_transformer, mask)
        
        cls_loss = cls_loss_fn(pred_eg, target_eg)
        
        # 反向传播
        optimizer.zero_grad()
        cls_loss.backward()
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=5.0)
        optimizer.step()
        
        total_loss += cls_loss.item() * batch_size
        
        del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
        del target_eg, x_embed, x_cnn, x_transformer, pred_eg, cls_loss
    
    num_samples = len(dataloader.dataset)
    if num_samples == 0:
        return 0.0
    return total_loss / num_samples


def eval_epoch(classifier, dataloader, cls_loss_fn, device):
    """验证一个epoch - 仅分类器，计算Top1/Top5/Top10准确率"""
    classifier.eval()
    
    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    correct_top10 = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            theta_norm = batch['theta_norm'].to(device)
            intensity_norm = batch['intensity_norm'].to(device)
            fwhm_norm = batch['fwhm_norm'].to(device)
            d_squared_norm = batch['d_squared_norm'].to(device)
            mask = batch['mask'].to(device)
            target_eg = batch['eg_idx'].to(device)
            
            batch_size = theta_norm.size(0)
            
            # 分类器前向传播
            x_embed = classifier.embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            x_cnn = classifier.cnn(x_embed)
            x_transformer = classifier.transformer(x_cnn, mask)
            pred_eg = classifier.classifier(x_transformer, mask)
            
            cls_loss = cls_loss_fn(pred_eg, target_eg)
            total_loss += cls_loss.item() * batch_size
            
            # Top-1 / Top-5 / Top-10 准确率
            _, top1_pred = torch.max(pred_eg, 1)
            top5_pred = torch.topk(pred_eg, k=5, dim=1).indices
            top10_pred = torch.topk(pred_eg, k=min(10, pred_eg.size(1)), dim=1).indices
            
            correct_top1 += (top1_pred == target_eg).sum().item()
            correct_top5 += sum(target_eg[j] in top5_pred[j] for j in range(batch_size))
            correct_top10 += sum(target_eg[j] in top10_pred[j] for j in range(batch_size))
            total += batch_size
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_eg, x_embed, x_cnn, x_transformer, pred_eg, cls_loss
    
    num_samples = len(dataloader.dataset)
    if num_samples == 0:
        return 0.0, 0.0, 0.0, 0.0
    
    avg_loss = total_loss / num_samples
    top1_acc = correct_top1 / total if total > 0 else 0.0
    top5_acc = correct_top5 / total if total > 0 else 0.0
    top10_acc = correct_top10 / total if total > 0 else 0.0
    
    return avg_loss, top1_acc, top5_acc, top10_acc


def test_classifier(classifier, test_loader, cls_loss_fn, device, num_eg_classes):
    """测试分类器 - 生成完整测试报告"""
    classifier.eval()
    
    all_preds = []
    all_targets = []
    all_probs = []
    total_loss = 0.0
    total = 0
    
    correct_top1 = 0
    correct_top5 = 0
    correct_top10 = 0
    
    with torch.no_grad():
        for batch in test_loader:
            theta_norm = batch['theta_norm'].to(device)
            intensity_norm = batch['intensity_norm'].to(device)
            fwhm_norm = batch['fwhm_norm'].to(device)
            d_squared_norm = batch['d_squared_norm'].to(device)
            mask = batch['mask'].to(device)
            target_eg = batch['eg_idx'].to(device)
            
            batch_size = theta_norm.size(0)
            
            x_embed = classifier.embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)
            x_cnn = classifier.cnn(x_embed)
            x_transformer = classifier.transformer(x_cnn, mask)
            pred_eg = classifier.classifier(x_transformer, mask)
            
            cls_loss = cls_loss_fn(pred_eg, target_eg)
            total_loss += cls_loss.item() * batch_size
            
            eg_probs = torch.softmax(pred_eg, dim=1)
            _, top1_pred = torch.max(pred_eg, 1)
            top5_pred = torch.topk(pred_eg, k=5, dim=1).indices
            top10_pred = torch.topk(pred_eg, k=min(10, pred_eg.size(1)), dim=1).indices
            
            correct_top1 += (top1_pred == target_eg).sum().item()
            correct_top5 += sum(target_eg[j] in top5_pred[j] for j in range(batch_size))
            correct_top10 += sum(target_eg[j] in top10_pred[j] for j in range(batch_size))
            total += batch_size
            
            all_preds.append(top1_pred.cpu())
            all_targets.append(target_eg.cpu())
            all_probs.append(eg_probs.cpu())
            
            del theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
            del target_eg, x_embed, x_cnn, x_transformer, pred_eg, cls_loss
    
    num_samples = len(test_loader.dataset)
    avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
    top1_acc = correct_top1 / total if total > 0 else 0.0
    top5_acc = correct_top5 / total if total > 0 else 0.0
    top10_acc = correct_top10 / total if total > 0 else 0.0
    
    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    all_probs = torch.cat(all_probs).numpy()
    
    # 生成混淆矩阵
    from sklearn.metrics import confusion_matrix, classification_report
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_eg_classes)))
    
    # 生成分类报告
    class_names = [f'EG{i+1}' for i in range(num_eg_classes)]
    cls_report = classification_report(
        all_targets, all_preds, 
        labels=list(range(num_eg_classes)),
        target_names=class_names,
        zero_division=0
    )
    
    # 每个EG的Top5准确率
    eg_top5_acc = {}
    for eg_idx in range(num_eg_classes):
        mask_eg = all_targets == eg_idx
        if mask_eg.sum() > 0:
            eg_targets = all_targets[mask_eg]
            eg_probs_sub = all_probs[mask_eg]
            eg_top5 = torch.topk(torch.from_numpy(eg_probs_sub), k=5, dim=1).indices.numpy()
            eg_correct = sum(eg_targets[j] in eg_top5[j] for j in range(len(eg_targets)))
            eg_top5_acc[eg_idx + 1] = eg_correct / len(eg_targets)
        else:
            eg_top5_acc[eg_idx + 1] = 0.0
    
    results = {
        'avg_loss': avg_loss,
        'top1_acc': top1_acc,
        'top5_acc': top5_acc,
        'top10_acc': top10_acc,
        'confusion_matrix': cm,
        'classification_report': cls_report,
        'eg_top5_acc': eg_top5_acc,
        'all_preds': all_preds,
        'all_targets': all_targets,
        'all_probs': all_probs,
    }
    
    return results


def generate_test_report(results, num_samples):
    """生成测试报告文本"""
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("CLASSIFIER TEST EVALUATION REPORT (Phase 5)")
    report_lines.append("=" * 60)
    report_lines.append(f"Test samples: {num_samples}")
    report_lines.append("")
    report_lines.append("Overall Metrics:")
    report_lines.append(f"  Classification Loss: {results['avg_loss']:.4f}")
    report_lines.append(f"  Top-1 Accuracy: {results['top1_acc']:.4f} ({results['top1_acc']*100:.2f}%)")
    report_lines.append(f"  Top-5 Accuracy: {results['top5_acc']:.4f} ({results['top5_acc']*100:.2f}%)")
    report_lines.append(f"  Top-10 Accuracy: {results['top10_acc']:.4f} ({results['top10_acc']*100:.2f}%)")
    report_lines.append("")
    report_lines.append("Per-EG Top-5 Accuracy:")
    report_lines.append("-" * 40)
    
    # 按晶系分组显示
    from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM
    crystal_system_egs = {}
    for eg_num in sorted(EG_TO_CRYSTAL_SYSTEM.keys()):
        cs = EG_TO_CRYSTAL_SYSTEM[eg_num]
        if cs not in crystal_system_egs:
            crystal_system_egs[cs] = []
        crystal_system_egs[cs].append(eg_num)
    
    for cs in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic']:
        if cs in crystal_system_egs:
            report_lines.append(f"\n  [{cs}]")
            for eg_num in crystal_system_egs[cs]:
                acc = results['eg_top5_acc'].get(eg_num, 0.0)
                report_lines.append(f"    EG{eg_num}: Top5 Acc = {acc:.4f} ({acc*100:.1f}%)")
    
    report_lines.append("")
    report_lines.append("Classification Report:")
    report_lines.append(results['classification_report'])
    report_lines.append("=" * 60)
    
    return "\n".join(report_lines)


def main():
    # ========== 显存优化设置 ==========
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    parser = argparse.ArgumentParser(description='XRD Indexing Classifier Training - Phase 5 (Classifier Only)')
    parser.add_argument('--resume', type=str, default=None, 
                        help='Resume training from checkpoint')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_cls',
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
    
    # Early stopping config
    early_stop_patience = 30
    early_stop_min_delta = 0.0001
    
    # LR scheduler config
    scheduler_type = 'cosine'
    scheduler_patience = 10
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Phase 5 Classifier Only Training")
    print("No regressor will be activated")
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
    
    # Create model
    print("\nCreating classifier model...")
    
    classifier = ClassificationModel(
        d_model=256, 
        num_eg=dataset.num_eg_classes
    )
    classifier.to(device)
    
    num_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    print(f"分类器参数数量: {num_params:,}")
    
    # Create loss function
    cls_loss_fn = ClassificationLoss()
    
    # Create optimizer
    optimizer = optim.AdamW(classifier.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Create learning rate scheduler
    warmup_epochs = 10
    
    if scheduler_type == 'cosine':
        cos_T_max = max_epochs - warmup_epochs
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                cos_epoch = epoch - warmup_epochs
                return (1 + math.cos(math.pi * cos_epoch / cos_T_max)) / 2
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        print(f"Using Warmup + CosineAnnealingLR scheduler, warmup={warmup_epochs}, T_max={max(max(0, cos_T_max), 1)}")
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=scheduler_patience, min_lr=1e-6)
        print(f"Using ReduceLROnPlateau scheduler, patience={scheduler_patience}")
    
    # Try to resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    best_val_acc = 0.0
    
    if args.resume:
        checkpoint = load_checkpoint(args.resume, classifier, optimizer, scheduler)
        if checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            best_val_acc = checkpoint['best_val_acc']
            print(f"Resuming from epoch {start_epoch}")
    elif os.path.exists(os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')) and not args.no_resume:
        if args.auto_resume:
            checkpoint_path = os.path.join(args.checkpoint_dir, 'checkpoint_latest.pth')
            checkpoint = load_checkpoint(checkpoint_path, classifier, optimizer, scheduler)
            if checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                best_val_loss = checkpoint['best_val_loss']
                best_val_acc = checkpoint['best_val_acc']
                print(f"Auto-resuming from epoch {start_epoch}")
        else:
            print("Found existing checkpoint. Use --auto_resume to resume or --no_resume to skip")
    
    # Training loop
    print("\nStarting classifier training...")
    print(f"Early stopping: starts after epoch 200, patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    epochs_without_improvement = 0
    training_start_time = time.time()
    
    history = ClassifierTrainingHistory()
    
    try:
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()
            
            train_loss = train_epoch(
                classifier, train_loader, cls_loss_fn, optimizer, device
            )
            
            val_loss, val_top1, val_top5, val_top10 = eval_epoch(
                classifier, val_loader, cls_loss_fn, device
            )
            
            # 定期清理CUDA缓存
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            if scheduler_type == 'cosine':
                scheduler.step()
            else:
                scheduler.step(val_loss)
            
            epoch_time = time.time() - epoch_start_time
            lr = optimizer.param_groups[0]['lr']
            
            history.append(train_loss, val_loss, val_top1, val_top5, val_top10, lr, epoch_time)
            
            if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                print(f"\nEpoch {epoch+1}/{max_epochs}")
                print(f"Time: {epoch_time:.2f}s | LR: {lr:.6f}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                print(f"Val Accuracy: Top1={val_top1:.4f} | Top5={val_top5:.4f} | Top10={val_top10:.4f}")
            
            # 早停机制：前200轮不启动，200轮后才开始检查
            if epoch >= 199:  # epoch从0开始，199表示第200轮
                if val_loss < best_val_loss - early_stop_min_delta:
                    best_val_loss = val_loss
                    best_val_acc = val_top1
                    os.makedirs('models_cls', exist_ok=True)
                    torch.save(classifier.state_dict(), 'models_cls/best_classifier.pth')
                    epochs_without_improvement = 0
                    if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                        print("Saved best model to models_cls/best_classifier.pth")
                else:
                    epochs_without_improvement += 1
            else:
                # 前200轮：只保存最佳模型，不计数早停
                if val_loss < best_val_loss - early_stop_min_delta:
                    best_val_loss = val_loss
                    best_val_acc = val_top1
                    os.makedirs('models_cls', exist_ok=True)
                    torch.save(classifier.state_dict(), 'models_cls/best_classifier.pth')
                    if (epoch + 1) % 5 == 0 or epoch == start_epoch:
                        print("Saved best model to models_cls/best_classifier.pth")
            
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, classifier, optimizer, scheduler, 
                               best_val_loss, best_val_acc, args.checkpoint_dir)
            
            if epoch >= 199 and epochs_without_improvement >= early_stop_patience:
                print(f"\nEarly stopping triggered: {early_stop_patience} epochs without improvement (after epoch 200)")
                print(f"Best val loss: {best_val_loss:.4f}")
                print(f"Best val accuracy: {best_val_acc:.4f}")
                save_checkpoint(epoch, classifier, optimizer, scheduler, 
                               best_val_loss, best_val_acc, args.checkpoint_dir)
                os.makedirs('models_cls', exist_ok=True)
                torch.save(classifier.state_dict(), 'models_cls/best_classifier_final.pth')
                print("Saved final model weights")
                break
        
        else:
            save_checkpoint(max_epochs - 1, classifier, optimizer, scheduler, 
                           best_val_loss, best_val_acc, args.checkpoint_dir)
            os.makedirs('models_cls', exist_ok=True)
            torch.save(classifier.state_dict(), 'models_cls/best_classifier_final.pth')
            print("Saved final model weights")
    
    except KeyboardInterrupt:
        print("\nUser interrupted. Saving checkpoint and history...")
        save_checkpoint(epoch, classifier, optimizer, scheduler, 
                       best_val_loss, best_val_acc, args.checkpoint_dir)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        history_path = os.path.join('./reports_cls', f'training_history_interrupted_{timestamp}.json')
        history.save_to_json(history_path)
        history.plot_losses('./reports_cls')
        print("Checkpoint and history saved. Training paused.")
        return
    
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        print("Saving checkpoint...")
        save_checkpoint(epoch, classifier, optimizer, scheduler, 
                       best_val_loss, best_val_acc, args.checkpoint_dir)
        print("Checkpoint saved")
        raise
    
    total_time = time.time() - training_start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    
    print(f"\nClassifier training complete!")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best val accuracy: {best_val_acc:.4f}")
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history_path = os.path.join('./reports_cls', f'training_history_{timestamp}.json')
    history.save_to_json(history_path)
    print(f"Training history saved to: {history_path}")
    
    history.plot_losses('./reports_cls')
    
    # ========== 测试集评估 ==========
    print("\n" + "=" * 60)
    print("Starting classifier test evaluation...")
    print("=" * 60)
    
    # 加载最佳模型权重
    print("\nLoading best model weights for evaluation...")
    classifier.load_state_dict(torch.load('models_cls/best_classifier.pth', map_location=device))
    
    # 执行测试
    test_results = test_classifier(classifier, test_loader, cls_loss_fn, device, dataset.num_eg_classes)
    
    # 生成并打印报告
    test_report = generate_test_report(test_results, len(test_loader.dataset))
    print(test_report)
    
    # 保存测试报告
    os.makedirs('reports_cls', exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    test_report_path = os.path.join('reports_cls', f'test_cls_report_{timestamp}.txt')
    with open(test_report_path, 'w', encoding='utf-8') as f:
        f.write(test_report)
    print(f"\nTest report saved to: {test_report_path}")
    
    # 保存混淆矩阵
    import pandas as pd
    cm_path = os.path.join('reports_cls', f'confusion_matrix_{timestamp}.csv')
    cm_df = pd.DataFrame(
        test_results['confusion_matrix'],
        index=[f'EG{i+1}' for i in range(dataset.num_eg_classes)],
        columns=[f'EG{i+1}' for i in range(dataset.num_eg_classes)]
    )
    cm_df.to_csv(cm_path)
    print(f"Confusion matrix saved to: {cm_path}")
    
    # 保存混淆矩阵图
    fig, ax = plt.subplots(figsize=(20, 18))
    im = ax.imshow(test_results['confusion_matrix'], cmap='Blues', aspect='auto')
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title('Confusion Matrix (Classifier Only)', fontsize=14)
    plt.colorbar(im, ax=ax)
    fig.savefig(os.path.join('reports_cls', f'confusion_matrix_{timestamp}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Confusion matrix plot saved to: reports_cls/confusion_matrix_{timestamp}.png")
    
    print("\nPhase 5 classifier training complete!")


if __name__ == '__main__':
    main()
