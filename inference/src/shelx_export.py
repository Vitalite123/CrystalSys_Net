# -*- coding: utf-8 -*-
"""
SHELX HKL 文件导出模块。

SHELX .hkl 文件格式 (3I4, 2F8.2, I4)，每行 32 字符：
    列  1- 4: h        (I4)
    列  5- 8: k        (I4)
    列  9-12: l        (I4)
    列 13-20: F²       (F8.2)
    列 21-28: σ(F²)    (F8.2)
    列 29-32: batch    (I4)
    末行:   0   0   0    0.00    0.00   0  (终止行)

用途：将 XRD 峰值表导出为 SHELX 兼容的 .hkl 文件，
      可直接导入 SHELXL/OLEX2 等晶体学软件。
"""
import os
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# F8.2 有效范围
_F82_MIN = -999999.99
_F82_MAX = 9999999.99
_TERMINATOR = "   0   0   0    0.00    0.00   0\n"


def _safe_float(value, default=0.0):
    """安全转 float，None/NaN 返回 default。"""
    if value is None:
        return default
    try:
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _clip_f82(value):
    """裁剪到 F8.2 可表示范围；NaN/None 视为 0.0。"""
    f = _safe_float(value, 0.0)
    if f > _F82_MAX:
        return _F82_MAX
    if f < _F82_MIN:
        return _F82_MIN
    return f


def format_shelx_line(h, k, l, f2, sigma, batch=1):
    """
    格式化单行 SHELX 记录（32 字符 + 换行）。

    σ 强制 >= 0.01 避免除零（SHELX 中 σ=0 会导致加权问题）。
    """
    sigma_safe = sigma if (sigma and sigma > 0) else 0.01
    return (f"{int(h):4d}{int(k):4d}{int(l):4d}"
            f"{_clip_f82(f2):8.2f}{_clip_f82(sigma_safe):8.2f}{int(batch):4d}\n")


def write_shelx_hkl(records, output_path, batch_number=1, sigma_default=1.0):
    """
    将 (h,k,l,F²,σ) 记录列表写入 SHELX .hkl 文件。

    Args:
        records: list[tuple] - 每项 (h,k,l,f2) 或 (h,k,l,f2,sigma)
        output_path: str - 输出 .hkl 路径
        batch_number: int - 批次号（默认 1）
        sigma_default: float - 当 record 缺省 σ 时的默认值

    Returns:
        int - 写入的反射数（不含终止行）；0 表示无数据（不创建文件）
    """
    if not records:
        logger.warning(f"[SHELX] 无反射数据，跳过写入 {output_path}")
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    n_written = 0
    n_clipped = 0
    lines = []

    for rec in records:
        if len(rec) == 4:
            h, k, l, f2 = rec
            sigma = sigma_default
        elif len(rec) >= 5:
            h, k, l, f2, sigma = rec[:5]
        else:
            continue

        # 跳过无效 hkl
        if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (h, k, l)):
            continue

        f2_val = _safe_float(f2, 0.0)
        if f2_val > _F82_MAX or f2_val < _F82_MIN:
            n_clipped += 1

        lines.append(format_shelx_line(h, k, l, f2_val, sigma, batch_number))
        n_written += 1

    if n_written == 0:
        logger.warning(f"[SHELX] 过滤后无有效反射，跳过写入 {output_path}")
        return 0

    lines.append(_TERMINATOR)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)

    if n_clipped > 0:
        logger.warning(f"[SHELX] {output_path}: {n_clipped} 个 F² 值超出 F8.2 范围已裁剪")

    logger.info(f"[SHELX] 写入 {n_written} 个反射到 {os.path.basename(output_path)}")
    return n_written


def df_to_shelx_hkl(df, output_path, hkl_source='columns',
                    f2_col='rel_I', sigma_col=None, sigma_default=1.0,
                    matched_only=False, batch_number=1):
    """
    通用 DataFrame → SHELX .hkl 转换。

    Args:
        df: pd.DataFrame - 峰值表
        output_path: str - 输出 .hkl 路径
        hkl_source: str - 'columns' 从 h,k,l 独立列读取 | 'tuple' 从 assigned_hkl 元组列读取
        f2_col: str - F² 取值列名
        sigma_col: str|None - σ(F²) 列名；None 用 sigma_default
        sigma_default: float - 缺省 σ(F²)
        matched_only: bool - 仅导出 matched=True 的行
        batch_number: int - 批次号

    Returns:
        int - 写入的反射数
    """
    if df is None or len(df) == 0:
        return 0

    df_work = df
    if matched_only and 'matched' in df.columns:
        df_work = df[df['matched']]
        if len(df_work) == 0:
            return 0

    records = []
    for _, row in df_work.iterrows():
        if hkl_source == 'tuple':
            hkl = row.get('assigned_hkl')
            if hkl is None:
                continue
            if isinstance(hkl, float) and np.isnan(hkl):
                continue
            if not isinstance(hkl, (tuple, list)) or len(hkl) < 3:
                continue
            h, k, l = hkl[0], hkl[1], hkl[2]
        else:  # 'columns'
            h = row.get('h')
            k = row.get('k')
            l = row.get('l')

        # 跳过无效 hkl
        if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (h, k, l)):
            continue

        f2 = row.get(f2_col, 1.0)
        if sigma_col and sigma_col in df.columns:
            sigma = row.get(sigma_col, sigma_default)
        else:
            sigma = sigma_default

        records.append((int(h), int(k), int(l), _safe_float(f2, 0.0), _safe_float(sigma, sigma_default)))

    return write_shelx_hkl(records, output_path, batch_number, sigma_default)


if __name__ == '__main__':
    # 自测：构造小 DataFrame 验证格式
    import tempfile

    print("=" * 60)
    print("SHELX HKL 导出模块自测")
    print("=" * 60)

    # 测试 1: 理论峰风格（h,k,l 独立列）
    df_theo = pd.DataFrame({
        '2theta': [10.0, 15.0, 20.0],
        'd': [8.84, 5.90, 4.43],
        'h': [1, 2, 3], 'k': [0, 0, 0], 'l': [0, 0, 0],
        'F': [1.0, 1.0, 1.0], 'rel_I': [1.0, 1.0, 1.0],
    })
    tmp = os.path.join(tempfile.gettempdir(), 'test_theo.hkl')
    n = df_to_shelx_hkl(df_theo, tmp, hkl_source='columns', f2_col='rel_I')
    print(f"\n[测试1] 理论峰: {n} 个反射 → {tmp}")
    with open(tmp) as f:
        print(f.read(), end='')

    # 测试 2: HKL 标定风格（assigned_hkl 元组列 + matched 过滤）
    df_hkl = pd.DataFrame({
        '2theta': [10.0, 15.0, 20.0],
        'I': [100.0, 50.0, 80.0],
        'assigned_hkl': [(1, 0, 0), None, (2, 0, 0)],
        'matched': [True, False, True],
    })
    tmp2 = os.path.join(tempfile.gettempdir(), 'test_hkl.hkl')
    n2 = df_to_shelx_hkl(df_hkl, tmp2, hkl_source='tuple', f2_col='I', matched_only=True)
    print(f"\n[测试2] HKL标定(matched_only): {n2} 个反射 → {tmp2}")
    with open(tmp2) as f:
        print(f.read(), end='')

    # 测试 3: Pawley 风格（h,k,l 列 + intensity 列）
    df_paw = pd.DataFrame({
        'h': [1, 2], 'k': [1, 0], 'l': [1, 0],
        'intensity': [95.5, 42.3],
    })
    tmp3 = os.path.join(tempfile.gettempdir(), 'test_paw.hkl')
    n3 = df_to_shelx_hkl(df_paw, tmp3, hkl_source='columns', f2_col='intensity')
    print(f"\n[测试3] Pawley: {n3} 个反射 → {tmp3}")
    with open(tmp3) as f:
        print(f.read(), end='')

    # 测试 4: 空数据
    n4 = df_to_shelx_hkl(pd.DataFrame(), '/tmp/empty.hkl')
    print(f"\n[测试4] 空数据: 返回 {n4}（应不创建文件）")

    print("\n=== 自测完成 ===")
