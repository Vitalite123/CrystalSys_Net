# -*- coding: utf-8 -*-
"""
XRD 寻峰模块。

源代码拷贝自 SimXRD_IZA/scripts/find_peaks_exp2.py，重构成 API：
    extract_peaks(x, y, ...)         # 输入数组
    extract_peaks_from_file(path, ...) # 输入文件

核心算法 7 步（与源脚本完全一致，保留所有参数）：
    1. Rachinger Kα2 剥离
    2. AsLS 背景扣除 (lam=1e5, p=0.01, niter=10)
    3. detect_step_size 自动步长
    4. scipy.signal.find_peaks (prominence=0.03, distance=int(0.16/step), width=int(0.04/step))
    5. peak_widths × step → FWHM
    6. d = WAVELENGTH / (2 sin(θ/2)), WAVELENGTH=1.54056
    7. I 归一化到 100 + 阈值 2.0% + 按 2θ 升序

CSV 输出格式（与 find_peaks_exp2.py 完全一致）：
    表头 2theta,d,I,FWHM
    数值 :.4f, :.4f, :.2f, :.4f
"""
import os
import numpy as np
import scipy.signal
import scipy.sparse
import scipy.sparse.linalg
import pandas as pd
from math import sin

from .data_loader import read_xyd_file, get_base_name

# 与源脚本完全一致的常量
WAVE_LENGTH = 1.54056


# =============================================================================
# 1. Rachinger 去除 Ka2（拷贝自 find_peaks_exp2.py）
# =============================================================================
def rachinger_remove_kalpha2(x, y, lambda1=1.54056, lambda2=1.54443, ratio=0.5):
    """Rachinger 校正：剥离 Kα2 贡献"""
    x = np.asarray(x)
    y = np.asarray(y)
    y_corrected = y.copy().astype(float)

    for i in range(len(x)):
        tth = x[i]
        theta = np.radians(tth / 2.0)
        sin_theta = sin(theta)
        sin_theta2 = (lambda2 / lambda1) * sin_theta

        if sin_theta2 > 1.0:
            continue

        theta2 = np.arcsin(sin_theta2)
        tth2 = 2.0 * np.degrees(theta2)
        idx = np.argmin(np.abs(x - tth2))

        if idx > i:
            y_corrected[i] = y[i] - ratio * y_corrected[idx]

    y_corrected[y_corrected < 0] = 0.0
    return y_corrected


# =============================================================================
# 2. ALS 背景扣除（拷贝自 find_peaks_exp2.py）
# =============================================================================
def als_baseline(intensity, lam=1e5, p=0.01, niter=10):
    """Asymmetric Least Squares 基线估计"""
    L = len(intensity)
    D = scipy.sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2), dtype=np.float64)
    D = D.tocsc()
    w = np.ones(L)
    baseline = intensity.copy()
    for _ in range(niter):
        W = scipy.sparse.diags(w, 0)
        Z = W + lam * D.dot(D.T)
        baseline = scipy.sparse.linalg.spsolve(Z, w * intensity)
        w = p * (intensity > baseline) + (1 - p) * (intensity < baseline)
    return baseline


# =============================================================================
# 3. 自动检测角度步长（拷贝自 find_peaks_exp2.py）
# =============================================================================
def detect_step_size(x):
    """自动检测角度步长（使用众数）"""
    if len(x) < 2:
        return 0.02

    differences = np.diff(x)
    unique_diffs, counts = np.unique(differences, return_counts=True)
    step = unique_diffs[np.argmax(counts)]

    return step


# =============================================================================
# 4. 寻峰主流程
# =============================================================================
def extract_peaks(x, y,
                  i_threshold=2.0,
                  prominence=0.03,
                  distance_deg=0.16,
                  width_deg=0.04,
                  wavelength=WAVE_LENGTH,
                  return_intermediate=False):
    """
    对原始谱图执行 Rachinger→AsLS→寻峰→FWHM→d→归一化→阈值过滤→排序。

    Args:
        x: np.ndarray - 2θ 角度数组
        y: np.ndarray - 强度数组
        i_threshold: float - 强度阈值（归一化后，%），默认 2.0
        prominence: float - scipy.signal.find_peaks 的 prominence 参数
        distance_deg: float - 寻峰最小距离（度），默认 0.16
        width_deg: float - 寻峰最小宽度（度），默认 0.04
        wavelength: float - X 射线波长，默认 1.54056
        return_intermediate: bool - 是否返回中间结果（供可视化用）

    Returns:
        peaks_df: pd.DataFrame - 列 ['2theta', 'd', 'I', 'FWHM']
        若 return_intermediate=True，额外返回 dict：
            {
                'x': 原始 2θ,
                'y': 原始强度,
                'y_nokalpha2': Kα2 校正后,
                'baseline': 背基线,
                'y_clean': 扣背景后,
                'step': 步长,
                'peaks_idx': 峰索引数组,
                'fwhm_list': FWHM 列表,
            }
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Step 1: Rachinger Kα2 剥离
    y_nokα2 = rachinger_remove_kalpha2(x, y, lambda1=wavelength)

    # Step 2: AsLS 背景
    baseline = als_baseline(y_nokα2)
    y_clean = y_nokα2 - baseline
    y_clean[y_clean < 0] = 0

    # Step 3: 自动检测步长
    step = detect_step_size(x)

    # 根据步长调整寻峰参数
    distance_points = max(1, int(distance_deg / step))
    width_points = max(1, int(width_deg / step))

    # Step 4: find_peaks（与源脚本参数完全一致）
    peaks, properties = scipy.signal.find_peaks(
        y_clean,
        distance=distance_points,
        prominence=prominence,
        width=width_points,
        rel_height=0.5
    )

    # Step 5: peak_widths × step → FWHM
    widths, _, _, _ = scipy.signal.peak_widths(y_clean, peaks, rel_height=0.5)
    fwhm_list = widths * step

    # Step 6: d 计算
    two_theta = x[peaks]
    intensity = y_clean[peaks]
    d_spacing = wavelength / (2 * np.sin(np.radians(two_theta / 2)))

    # Step 7: 强度归一化到 100 + 阈值过滤 + 排序
    if len(intensity) > 0 and np.max(intensity) > 0:
        intensity_normalized = (intensity / np.max(intensity)) * 100
    else:
        intensity_normalized = intensity

    peak_table = np.column_stack([two_theta, d_spacing, intensity_normalized, fwhm_list])

    mask = intensity_normalized >= i_threshold
    peak_table = peak_table[mask]

    peak_table = peak_table[peak_table[:, 0].argsort()]

    peaks_df = pd.DataFrame(peak_table, columns=['2theta', 'd', 'I', 'FWHM'])

    if return_intermediate:
        intermediate = {
            'x': x,
            'y': y,
            'y_nokalpha2': y_nokα2,
            'baseline': baseline,
            'y_clean': y_clean,
            'step': step,
            'peaks_idx': peaks,
            'fwhm_list': fwhm_list,
        }
        return peaks_df, intermediate
    return peaks_df


def extract_peaks_from_file(filepath,
                             output_dir=None,
                             i_threshold=2.0,
                             prominence=0.03,
                             distance_deg=0.16,
                             width_deg=0.04,
                             wavelength=WAVE_LENGTH,
                             return_intermediate=False):
    """
    从 xyd/txt 文件提取峰值，可选写 CSV（格式与 find_peaks_exp2.py 完全一致）。

    Args:
        filepath: str - xyd/txt 文件路径
        output_dir: str or None - 若非 None，则在该目录写 <base>_peaks.csv
        其余参数见 extract_peaks()

    Returns:
        peaks_df: pd.DataFrame - 列 ['2theta', 'd', 'I', 'FWHM']
        若 return_intermediate=True，额外返回 dict（同 extract_peaks）
    """
    x, y = read_xyd_file(filepath)
    if x is None:
        raise ValueError(f"无法读取文件: {filepath}")

    result = extract_peaks(x, y,
                           i_threshold=i_threshold,
                           prominence=prominence,
                           distance_deg=distance_deg,
                           width_deg=width_deg,
                           wavelength=wavelength,
                           return_intermediate=return_intermediate)

    if return_intermediate:
        peaks_df, intermediate = result
    else:
        peaks_df = result

    # 写 CSV：格式与 find_peaks_exp2.py 完全一致
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        base_name = get_base_name(filepath)
        output_file = os.path.join(output_dir, f"{base_name}_peaks.csv")

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("2theta,d,I,FWHM\n")
            for _, row in peaks_df.iterrows():
                f.write(f"{row['2theta']:.4f},{row['d']:.4f},{row['I']:.2f},{row['FWHM']:.4f}\n")

    if return_intermediate:
        return peaks_df, intermediate
    return peaks_df
