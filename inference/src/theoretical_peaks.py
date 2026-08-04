# -*- coding: utf-8 -*-
"""
理论峰计算模块：基于 (SG, 晶胞参数) 生成理论衍射峰表。

技术路线（详见 inference_plan.md §4.5）：
    pymatgen XRDCalculator + Structure.from_spacegroup

关键约定（沿用 SimMat_IZA/scripts/cif_to_peaks_SimMat.py）：
    - 波长: CU_KA1 = 1.54056 Å (Cu Kα1)
    - 2θ 范围: 5.0 - 60.0°
    - 强度: F=1.00, rel_I=1.0000（占位，不依赖结构因子）
    - 输出 CSV 格式: 2theta,d,(h;k;l),F,rel_I

注意：
    - 7 个回归器独立训练，每个有自己的 embedding，但本模块只关心 (SG, 晶胞参数) → 理论峰
    - 强度=1 占位，hkl 标定仅用 2θ 匹配（inference_plan.md §6.2 决策）
"""
import os
import math
import logging
import numpy as np
import pandas as pd

# pymatgen 2026.5.4 的正确导入路径
from pymatgen.symmetry.groups import SpaceGroup
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

logger = logging.getLogger(__name__)


# =============================================================================
# 常量（与 SimMat_IZA/scripts/cif_to_peaks_SimMat.py 一致）
# =============================================================================
WAVELENGTH = 1.54056          # Cu Kα1, Å
TWO_THETA_MIN = 5.0           # 2θ 下限（推理模块新增，避免 0° 附近无意义峰）
TWO_THETA_MAX = 60.0          # 2θ 上限（与 SimXRD_IZA 一致）
MAX_HKL = 15                  # hkl 搜索范围（-MAX_HKL ~ MAX_HKL）

# 用作占位原子（不关心真实强度，只用 SG 消光规则）
# Si 在 (0,0,0) 通用位置，结构因子非零，避免原子位置导致的消光
_PLACEHOLDER_SPECIES = ['Si']
_PLACEHOLDER_COORDS = [[0.0, 0.0, 0.0]]


def _write_csv(df: pd.DataFrame, output_csv: str):
    """将理论峰 DataFrame 写入 CSV（格式: 2theta,d,(h;k;l),F,rel_I）"""
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, 'w', encoding='utf-8') as f:
        f.write("2theta,d,(h;k;l),F,rel_I\n")
        for _, row in df.iterrows():
            hkl_str = f"({int(row['h'])};{int(row['k'])};{int(row['l'])})"
            f.write(f"{row['2theta']:.4f},{row['d']:.4f},{hkl_str},"
                    f"{row['F']:.2f},{row['rel_I']:.4f}\n")


def _write_csv_and_hkl(df: pd.DataFrame, output_csv: str):
    """写理论峰 CSV + SHELX .hkl（同路径，扩展名 .hkl）。"""
    _write_csv(df, output_csv)
    from .shelx_export import df_to_shelx_hkl
    hkl_path = os.path.splitext(output_csv)[0] + '.hkl'
    df_to_shelx_hkl(
        df, hkl_path,
        hkl_source='columns',
        f2_col='rel_I',
        sigma_default=1.0,
        matched_only=False,
    )


def compute_theoretical_peaks(
    sg_number: int,
    a: float, b: float, c: float,
    alpha: float, beta: float, gamma: float,
    wavelength: float = WAVELENGTH,
    two_theta_min: float = TWO_THETA_MIN,
    two_theta_max: float = TWO_THETA_MAX,
    output_csv: str = None,
) -> pd.DataFrame:
    """
    基于 (SG, 晶胞参数) 生成理论衍射峰表。

    实现策略：
        1. 优先使用缓存快速路径（SG→允许 hkl 列表已缓存，仅重算 d/2θ）
        2. 缓存失败时回退到原 pymatgen 路径（保证健壮性）

    Args:
        sg_number: int - 空间群编号 (1-230)
        a, b, c: float - 晶胞边长 (Å)
        alpha, beta, gamma: float - 晶胞角度 (°)
        wavelength: float - X 射线波长 (Å)，默认 Cu Kα1
        two_theta_min, two_theta_max: float - 2θ 范围
        output_csv: str - 若非 None，写入 CSV 文件

    Returns:
        pd.DataFrame，列：[2theta, d, h, k, l, F, rel_I]
        - 2theta, d: 4 位小数
        - F=1.00, rel_I=1.0000（强度=1 占位）
        - 按 2θ 升序

    Raises:
        ValueError: SG 编号非法或晶胞参数无效
    """
    # === 缓存快速路径 ===
    try:
        from .theoretical_peaks_cache import (
            get_allowed_hkls_for_sg, compute_d_and_two_theta
        )
        hkl_list = get_allowed_hkls_for_sg(
            sg_number, max_hkl=MAX_HKL, wavelength=wavelength
        )
        rows = compute_d_and_two_theta(
            hkl_list, a, b, c, alpha, beta, gamma,
            wavelength, two_theta_min, two_theta_max
        )
        df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=['2theta', 'd', 'h', 'k', 'l', 'F', 'rel_I']
        )
        if output_csv:
            _write_csv_and_hkl(df, output_csv)
        return df
    except Exception:
        # 缓存路径失败，回退到原 pymatgen 路径
        pass

    # === 原 pymatgen 路径（fallback） ===
    # 1. 构建 Lattice
    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)

    # 2. 用 Structure.from_spacegroup 强制 SG（生成对称等价原子）
    try:
        structure = Structure.from_spacegroup(
            sg_number, lattice,
            _PLACEHOLDER_SPECIES, _PLACEHOLDER_COORDS,
        )
    except Exception as e:
        raise ValueError(f"无法用 SG={sg_number} 构建结构: {e}") from e

    # 3. 用 XRDCalculator 计算衍射峰
    if abs(wavelength - 1.54056) < 1e-6:
        calc = XRDCalculator(wavelength='CuKa1')
    else:
        calc = XRDCalculator(wavelength=wavelength)

    pattern = calc.get_pattern(
        structure,
        two_theta_range=(two_theta_min, two_theta_max),
    )

    # 4. 整理结果
    rows = []
    for i in range(len(pattern.x)):
        two_theta = float(pattern.x[i])
        for hkl_dict in pattern.hkls[i]:
            hkl = hkl_dict['hkl']
            h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
            d = wavelength / (2.0 * math.sin(math.radians(two_theta / 2.0)))
            rows.append({
                '2theta': two_theta,
                'd': d,
                'h': h, 'k': k, 'l': l,
                'F': 1.00,
                'rel_I': 1.0000,
            })

    df = pd.DataFrame(rows)
    if len(df) == 0:
        df = pd.DataFrame(columns=['2theta', 'd', 'h', 'k', 'l', 'F', 'rel_I'])
    else:
        df = df.sort_values(['2theta', 'h', 'k', 'l']).reset_index(drop=True)

    if output_csv:
        _write_csv_and_hkl(df, output_csv)

    return df


def compute_theoretical_peaks_for_top5(
    top5_results: list,
    wavelength: float = WAVELENGTH,
    two_theta_min: float = TWO_THETA_MIN,
    two_theta_max: float = TWO_THETA_MAX,
    output_dir: str = None,
    base_name: str = None,
) -> list:
    """
    对 Top5 EG 的所有 SG 候选依次计算理论峰。

    Args:
        top5_results: list[dict] - XRDIndexingPredictor.predict() 的返回值
            每项含: rank, eg_num, sg_nums, cell_params_initial, ...
        wavelength, two_theta_min, two_theta_max: 计算参数
        output_dir: str - 若非 None，每个 (rank, sg) 保存一个 CSV
            文件名: <base_name>_rank{rank}_sg{sg_num}_theo.csv
        base_name: str - 文件名前缀（如 'ABW_xrd'）

    Returns:
        list[dict]，与输入长度相同，每项追加 'theoretical_peaks' 字段：
            [{
                'rank': 1, 'eg_num': 40, 'sg_nums': [46, 74], ...,
                'theoretical_peaks': [  # 与 sg_nums 一一对应
                    {'sg_num': 46, 'sg_name': 'Pccm', 'peaks_df': df, 'csv_path': str|None, 'n_peaks': int},
                    {'sg_num': 74, 'sg_name': 'Imma', 'peaks_df': df, 'csv_path': str|None, 'n_peaks': int},
                ]
            }, ...]
    """
    # 延迟导入 SG 名称查询
    from .eg_sg_mapping import get_sg_name

    output_results = []
    for cand in top5_results:
        rank = cand['rank']
        eg_num = cand['eg_num']
        cp = cand['cell_params_initial']
        sg_nums = cand.get('sg_nums', [])

        # 该 EG 的所有 SG 候选
        theo_list = []
        for j, sg_num in enumerate(sg_nums):
            sg_name = get_sg_name(sg_num)
            logger.info(f"[TheoPeaks] Rank#{rank} EG{eg_num} "
                        f"SG={sg_num}({sg_name}) [{j+1}/{len(sg_nums)}]...")
            try:
                # CSV 路径
                csv_path = None
                if output_dir and base_name:
                    csv_path = os.path.join(
                        output_dir,
                        f"{base_name}_rank{rank}_sg{sg_num}_theo.csv"
                    )

                # 计算
                df = compute_theoretical_peaks(
                    sg_number=sg_num,
                    a=cp['a'], b=cp['b'], c=cp['c'],
                    alpha=cp['alpha'], beta=cp['beta'], gamma=cp['gamma'],
                    wavelength=wavelength,
                    two_theta_min=two_theta_min,
                    two_theta_max=two_theta_max,
                    output_csv=csv_path,
                )
                logger.info(f"[TheoPeaks] Rank#{rank} SG={sg_num}({sg_name}) "
                            f"完成: {len(df)} 个峰")
                theo_list.append({
                    'sg_num': sg_num,
                    'sg_name': sg_name,
                    'peaks_df': df,
                    'csv_path': csv_path,
                    'n_peaks': len(df),
                    'status': 'ok',
                    'error': None,
                })
            except Exception as e:
                logger.error(f"[TheoPeaks] Rank#{rank} SG={sg_num}({sg_name}) "
                             f"失败: {e}")
                theo_list.append({
                    'sg_num': sg_num,
                    'sg_name': sg_name,
                    'peaks_df': None,
                    'csv_path': None,
                    'n_peaks': 0,
                    'status': f'error: {e}',
                    'error': str(e),
                })

        # 复制原 cand 并追加 theoretical_peaks
        new_cand = dict(cand)
        new_cand['theoretical_peaks'] = theo_list
        output_results.append(new_cand)

    return output_results


if __name__ == '__main__':
    # 自测：对单一 (SG, 晶胞参数) 计算理论峰
    print("=" * 60)
    print("自测: SG=74 (Imma), a=10.011, b=5.876, c=8.888, 90/90/90")
    print("=" * 60)
    df = compute_theoretical_peaks(
        sg_number=74,
        a=10.011, b=5.876, c=8.888,
        alpha=90.0, beta=90.0, gamma=90.0,
        output_csv=None,
    )
    print(f"总峰数: {len(df)}")
    print(df.head(10).to_string(index=False))
    print("...")
    print(df.tail(5).to_string(index=False))
