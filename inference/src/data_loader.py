# -*- coding: utf-8 -*-
"""
数据加载模块：读取实验 XRD 谱文件 (.xyd / .txt)

复用 SimXRD_IZA/scripts/find_peaks_exp2.py:read_xyd_file() 逻辑，
仅做轻量包装：转 DataFrame + 列名规范化。
"""
import os
import numpy as np
import pandas as pd


def read_xyd_file(filepath):
    """
    读取 txt/xyd 文件，支持多种格式：
    - 科学计数法或小数格式
    - 空格或逗号分隔
    - 每行一个数据点或所有数据在一行
    - 不同数量的头部注释行

    返回: (x, y) 两个 numpy 数组 (2θ, 强度)，读失败返回 (None, None)
    """
    data = []

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    # 跳过头部注释行（以 # 开头或包含元数据关键词）
    data_start_idx = 0
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if line_stripped.startswith('#'):
            continue
        if any(keyword in line_stripped.lower() for keyword in
               ['from verified', 'diffractometer', 'wavelength', 'source',
                'framework', 'sample', 'id:']):
            continue
        if any(char.isdigit() for char in line_stripped):
            data_start_idx = i
            break

    for i in range(data_start_idx, len(lines)):
        line = lines[i].strip()
        if not line:
            continue

        # 情况1：逗号分隔
        if ',' in line:
            parts = line.split(',')
            if len(parts) > 2:  # 所有数据在一行
                for j in range(0, len(parts) - 1, 2):
                    try:
                        data.append([float(parts[j]), float(parts[j + 1])])
                    except Exception:
                        continue
            elif len(parts) >= 2:  # 每行一个数据点
                try:
                    data.append([float(parts[0]), float(parts[1])])
                except Exception:
                    continue
        # 情况2：空格分隔
        else:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    data.append([float(parts[0]), float(parts[1])])
                except Exception:
                    continue

    # 兜底：合并所有数据行处理逗号分隔
    if not data and data_start_idx < len(lines):
        all_data = ''.join(lines[data_start_idx:])
        if ',' in all_data:
            parts = all_data.split(',')
            start_idx = 0
            if len(parts) > 0:
                first_part = parts[0].strip()
                if not first_part or first_part == '2' or first_part == '2theta':
                    start_idx = 1
            for j in range(start_idx, len(parts) - 1, 2):
                try:
                    data.append([float(parts[j]), float(parts[j + 1])])
                except Exception:
                    continue

    if data:
        data = np.array(data)
        return data[:, 0], data[:, 1]
    else:
        return None, None


def load_xyd(filepath):
    """
    加载 xyd/txt 文件并返回 DataFrame。

    Args:
        filepath: str - xyd/txt 文件路径

    Returns:
        df: pd.DataFrame - 列 ['2theta', 'intensity']，按 2θ 升序
        若读失败抛出 ValueError
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")

    x, y = read_xyd_file(filepath)
    if x is None or len(x) == 0:
        raise ValueError(f"无法读取文件或文件为空: {filepath}")

    df = pd.DataFrame({'2theta': x, 'intensity': y})
    df = df.sort_values('2theta').reset_index(drop=True)
    return df


def get_base_name(filepath):
    """获取文件名（不含扩展名），用于输出文件命名"""
    return os.path.splitext(os.path.basename(filepath))[0]
