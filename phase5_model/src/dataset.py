import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os

from .data_loader import load_complete_dataset, load_peak_file
from .preprocessor import preprocess_single_sample

class XRDataset(Dataset):
    """
    XRD峰位数据集类
    
    用于加载和预处理XRD峰位数据，准备输入到深度学习模型中
    """
    
    def __init__(self, csv_path, max_peaks=20, preprocess_config=None):
        """
        Args:
            csv_path: str - 完整数据集CSV文件路径
            max_peaks: int - 最大峰数，不足填充，超过截取
            preprocess_config: dict - 预处理配置
        """
        self.csv_path = csv_path
        self.max_peaks = max_peaks
        self.preprocess_config = preprocess_config
        
        # 加载数据集
        self.dataset_df = load_complete_dataset(csv_path)
        
        # 解析EG标签，创建映射
        self.eg_labels = self.dataset_df['eg_id'].unique()
        self.eg_to_idx = {eg: idx for idx, eg in enumerate(self.eg_labels)}
        
        # 添加：从索引到 EG 编号（1-101）的映射
        # EG ID 格式: "EG29", "EG101" -> 提取数字 29, 101
        self.idx_to_eg_num = {}
        for eg_label in self.eg_labels:
            eg_num = int(eg_label.replace('EG', ''))  # 提取编号 1-101
            idx = self.eg_to_idx[eg_label]
            self.idx_to_eg_num[idx] = eg_num
        
        self.num_eg_classes = len(self.eg_labels)
        
        # 过滤有效样本（有峰位路径的）
        self.valid_indices = self._get_valid_indices()
        self.dataset_df = self.dataset_df.iloc[self.valid_indices].reset_index(drop=True)
        
        print(f"数据集加载完成: {len(self)} 个有效样本")
        print(f"消光群类别数: {self.num_eg_classes}")
    
    def _get_valid_indices(self):
        """
        获取有效的样本索引（峰位文件存在的）
        修复：处理路径格式问题，支持Unix和Windows路径格式
        """
        valid_indices = []
        invalid_count = 0
        for idx, row in self.dataset_df.iterrows():
            peak_path = row['peak_table_path']
            
            # 检查路径是否为有效字符串
            if not isinstance(peak_path, str) or not peak_path.strip():
                invalid_count += 1
                continue
            
            # 尝试多种路径格式转换
            paths_to_try = []
            
            # 1. 原始路径
            paths_to_try.append(peak_path)
            
            # 2. 规范化路径（处理不同的分隔符）
            paths_to_try.append(os.path.normpath(peak_path))
            
            # 3. 转换Unix路径为Windows路径（将/替换为\）
            if '/' in peak_path and '\\' not in peak_path:
                windows_path = peak_path.replace('/', '\\')
                paths_to_try.append(windows_path)
                paths_to_try.append(os.path.normpath(windows_path))
            
            # 4. 尝试去掉可能的引号或空格
            stripped_path = peak_path.strip().strip('"').strip("'")
            if stripped_path != peak_path:
                paths_to_try.append(stripped_path)
                paths_to_try.append(os.path.normpath(stripped_path))
            
            # 检查所有可能的路径
            file_exists = False
            for test_path in paths_to_try:
                if os.path.exists(test_path):
                    peak_path = test_path  # 使用有效的路径
                    file_exists = True
                    break
            
            if file_exists:
                valid_indices.append(idx)
            else:
                invalid_count += 1
                # 打印警告信息（可选）
                # print(f"警告: 样本 {idx} 的峰位文件不存在: {peak_path}")
        
        if invalid_count > 0:
            print(f"过滤掉 {invalid_count} 个无效样本（峰位文件不存在）")
        
        return valid_indices
    
    def __len__(self):
        return len(self.dataset_df)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        Returns:
            sample: dict - 包含预处理后的特征和标签
        """
        row = self.dataset_df.iloc[idx]
        
        # 加载峰位数据
        peak_path = row['peak_table_path']
        
        # 尝试多种路径格式（与_get_valid_indices保持一致）
        paths_to_try = [peak_path, os.path.normpath(peak_path)]
        if '/' in peak_path and '\\' not in peak_path:
            paths_to_try.append(peak_path.replace('/', '\\'))
            paths_to_try.append(os.path.normpath(peak_path.replace('/', '\\')))
        
        # 找到有效的路径
        valid_path = None
        for test_path in paths_to_try:
            if os.path.exists(test_path):
                valid_path = test_path
                break
        
        if valid_path is None:
            raise FileNotFoundError(f"峰位文件不存在: {peak_path}")
        
        peaks = load_peak_file(valid_path)
        
        # 预处理
        processed = preprocess_single_sample(peaks, self.max_peaks, self.preprocess_config)
        
        # 获取标签
        eg_label = row['eg_id']
        eg_idx = self.eg_to_idx[eg_label]
        eg_num = self.idx_to_eg_num[eg_idx]  # EG 编号 1-101
        
        # 获取晶胞参数
        cell_params = torch.tensor([
            row['a'],
            row['b'],
            row['c'],
            row['alpha'],
            row['beta'],
            row['gamma']
        ], dtype=torch.float32)
        
        # 获取空间群编号
        sg_number = row['sg_number']
        sg_tensor = torch.tensor(sg_number if not pd.isna(sg_number) else -1, dtype=torch.int32)
        
        # 转换为PyTorch张量
        sample = {
            'theta': torch.tensor(processed['theta'], dtype=torch.float32),
            'intensity': torch.tensor(processed['intensity'], dtype=torch.float32),
            'fwhm': torch.tensor(processed['fwhm'], dtype=torch.float32),
            'theta_norm': torch.tensor(processed['theta_norm'], dtype=torch.float32),
            'intensity_norm': torch.tensor(processed['intensity_norm'], dtype=torch.float32),
            'fwhm_norm': torch.tensor(processed['fwhm_norm'], dtype=torch.float32),
            'd_squared_norm': torch.tensor(processed['d_squared_norm'], dtype=torch.float32),
            'd_squared_raw': torch.tensor(processed['d_squared_raw'], dtype=torch.float32),
            'mask': torch.tensor(processed['mask'], dtype=torch.float32),
            'eg_label': eg_label,
            'eg_idx': torch.tensor(eg_idx, dtype=torch.long),
            'eg_num': torch.tensor(eg_num, dtype=torch.long),  # EG 编号 1-101，用于晶系约束
            'cell_params': cell_params,
            'sg_number': sg_tensor,
            'peak_structure': row['peak_structure'],
            'cif_structure': row['cif_structure']
        }
        
        return sample
    
    def get_eg_distribution(self):
        """
        获取消光群分布统计
        
        Returns:
            distribution: dict - {eg_id: count}
        """
        distribution = self.dataset_df['eg_id'].value_counts().to_dict()
        return distribution
    
    def get_eg_labels(self):
        """
        获取所有消光群标签
        
        Returns:
            eg_labels: list - 消光群标签列表
        """
        return list(self.eg_labels)
    
    def get_eg_index(self, eg_label):
        """
        获取消光群对应的索引
        
        Args:
            eg_label: str - 消光群标签
        
        Returns:
            idx: int - 索引
        """
        return self.eg_to_idx.get(eg_label, -1)

def collate_fn(batch):
    """
    DataLoader批处理函数
    
    Args:
        batch: list of dict - 每个样本包含预处理后的数据
    
    Returns:
        batched: dict - 批量处理后的数据
    """
    keys = batch[0].keys()
    batched = {}
    
    for key in keys:
        # 跳过字符串类型的字段
        if isinstance(batch[0][key], str):
            batched[key] = [sample[key] for sample in batch]
        else:
            batched[key] = torch.stack([sample[key] for sample in batch])
    
    return batched

if __name__ == '__main__':
    # 测试数据集类
    dataset_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv'
    
    print("正在创建数据集...")
    dataset = XRDataset(dataset_path, max_peaks=20)
    
    print(f"\n数据集大小: {len(dataset)}")
    
    # 获取第一个样本
    sample = dataset[0]
    print(f"\n第一个样本信息:")
    print(f"peak_structure: {sample['peak_structure']}")
    print(f"eg_label: {sample['eg_label']}")
    print(f"eg_idx: {sample['eg_idx']}")
    print(f"cell_params: {sample['cell_params']}")
    print(f"sg_number: {sample['sg_number']}")
    
    print(f"\n特征形状:")
    print(f"theta: {sample['theta'].shape}")
    print(f"intensity: {sample['intensity'].shape}")
    print(f"fwhm: {sample['fwhm'].shape}")
    print(f"mask: {sample['mask']}")
    
    # 测试DataLoader
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    
    print(f"\n测试DataLoader (batch_size=4):")
    for batch in dataloader:
        print(f"batch['theta'].shape: {batch['theta'].shape}")
        print(f"batch['intensity_norm'].shape: {batch['intensity_norm'].shape}")
        print(f"batch['eg_idx'].shape: {batch['eg_idx'].shape}")
        print(f"batch['cell_params'].shape: {batch['cell_params'].shape}")
        print(f"batch['mask'].shape: {batch['mask'].shape}")
        break
    
    # 查看消光群分布
    distribution = dataset.get_eg_distribution()
    print(f"\n消光群分布（前10个）:")
    for eg, count in sorted(distribution.items())[:10]:
        print(f"  {eg}: {count}")
