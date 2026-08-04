import pandas as pd
import numpy as np
import os

def load_complete_dataset(csv_path):
    """
    加载完整数据集CSV文件
    
    Args:
        csv_path: str - 完整数据集CSV文件路径
    
    Returns:
        df: pd.DataFrame - 包含所有样本信息的DataFrame
    """
    df = pd.read_csv(csv_path)
    return df

def load_peak_file(peak_file_path):
    """
    加载单个峰位文件
    
    Args:
        peak_file_path: str - 峰位CSV文件路径
    
    Returns:
        peaks: dict - 包含峰位信息的字典
            - theta: np.ndarray - 2θ角度 (°)
            - d: np.ndarray - d-spacing (Å)
            - intensity: np.ndarray - 峰强度
            - fwhm: np.ndarray - 半峰宽
    """
    if not os.path.exists(peak_file_path):
        raise FileNotFoundError(f"峰位文件不存在: {peak_file_path}")
    
    df = pd.read_csv(peak_file_path)
    
    # 处理不同的列名格式
    theta_col = '2theta' if '2theta' in df.columns else ('2Theta' if '2Theta' in df.columns else None)
    d_col = 'd' if 'd' in df.columns else None
    
    # 尝试多种强度列名
    intensity_col = None
    for col in ['I', 'intensity', 'rel_I', 'relative_intensity']:
        if col in df.columns:
            intensity_col = col
            break
    
    # 尝试多种FWHM列名
    fwhm_col = None
    for col in ['FWHM', 'fwhm', 'width']:
        if col in df.columns:
            fwhm_col = col
            break
    
    if theta_col is None:
        raise ValueError(f"峰位文件 {peak_file_path} 缺少2theta列")
    if d_col is None:
        raise ValueError(f"峰位文件 {peak_file_path} 缺少d列")
    if intensity_col is None:
        raise ValueError(f"峰位文件 {peak_file_path} 缺少I/intensity/rel_I列")
    
    peaks = {
        'theta': df[theta_col].values.astype(np.float32),
        'd': df[d_col].values.astype(np.float32),
        'intensity': df[intensity_col].values.astype(np.float32),
    }
    
    # 处理缺少FWHM的情况，使用默认值0.1
    if fwhm_col is None:
        num_peaks = len(peaks['theta'])
        peaks['fwhm'] = np.full(num_peaks, 0.1, dtype=np.float32)
    else:
        peaks['fwhm'] = df[fwhm_col].values.astype(np.float32)
    
    return peaks

def load_all_peaks_from_dataset(dataset_df, base_path='.'):
    """
    从数据集DataFrame加载所有峰位数据
    
    Args:
        dataset_df: pd.DataFrame - 完整数据集
        base_path: str - 基础路径，用于解析peak_table_path
    
    Returns:
        peaks_dict: dict - {peak_table_path: peaks_dict}
    """
    peaks_dict = {}
    
    for idx, row in dataset_df.iterrows():
        peak_path = row['peak_table_path']
        
        if isinstance(peak_path, str) and peak_path:
            try:
                peaks = load_peak_file(peak_path)
                peaks_dict[peak_path] = peaks
            except Exception as e:
                print(f"加载峰位文件失败 {peak_path}: {e}")
    
    return peaks_dict

def get_sample_info(dataset_df, index):
    """
    获取单个样本的信息
    
    Args:
        dataset_df: pd.DataFrame - 完整数据集
        index: int - 样本索引
    
    Returns:
        sample_info: dict - 样本信息
    """
    row = dataset_df.iloc[index]
    
    sample_info = {
        'peak_table_path': row['peak_table_path'],
        'cif_path': row['cif_path'],
        'peak_structure': row['peak_structure'],
        'cif_structure': row['cif_structure'],
        'data_source': row['data_source'],
        'cif_source': row['cif_source'],
        'match_rule': row['match_rule'],
        'sg_number': row['sg_number'] if not pd.isna(row['sg_number']) else None,
        'eg_id': row['eg_id'],
        'cell_params': {
            'a': row['a'],
            'b': row['b'],
            'c': row['c'],
            'alpha': row['alpha'],
            'beta': row['beta'],
            'gamma': row['gamma']
        },
        'xrd_seed': row['xrd_seed'],
        'peak_type': row['peak_type']
    }
    
    return sample_info

if __name__ == '__main__':
    # 测试数据加载
    dataset_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv'
    
    print("正在加载数据集...")
    df = load_complete_dataset(dataset_path)
    print(f"数据集大小: {len(df)} 个样本")
    print(f"列名: {df.columns.tolist()}")
    
    # 查看前5个样本
    print("\n前5个样本信息:")
    print(df[['peak_structure', 'eg_id', 'a', 'b', 'c', 'alpha', 'beta', 'gamma']].head())
    
    # 测试加载单个峰位文件
    first_peak_path = df.iloc[0]['peak_table_path']
    print(f"\n测试加载峰位文件: {first_peak_path}")
    peaks = load_peak_file(first_peak_path)
    print(f"峰位数量: {len(peaks['theta'])}")
    print(f"theta范围: [{peaks['theta'].min():.2f}, {peaks['theta'].max():.2f}]")
    print(f"强度范围: [{peaks['intensity'].min():.2f}, {peaks['intensity'].max():.2f}]")
    print(f"FWHM范围: [{peaks['fwhm'].min():.4f}, {peaks['fwhm'].max():.4f}]")