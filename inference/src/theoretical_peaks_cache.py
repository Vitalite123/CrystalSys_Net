# -*- coding: utf-8 -*-
"""
理论峰缓存模块：SG → 允许 hkl 列表缓存，避免重复构建 pymatgen Structure。

核心原理（inference_plan.md §14.3 第1404行）：
    消光规则仅依赖空间群编号，与晶胞参数无关。
    缓存允许 hkl 列表后，每次只需用度规张量重算 d/2θ。

性能收益：
    首次调用构建缓存（~20-30s/SG，取决于 SG 对称性高低），后续命中缓存（<5ms/SG）。
    完整流水线中同一 SG 被调用多次（初始+精修后），缓存可节省 ~50% 理论峰计算时间。

优化说明：
    2θ 范围根据 max_hkl 精确计算（而非固定 180°），避免 pymatgen 枚举百万级无用反射。
    对 max_hkl=20、a=50Å 参考晶格，2θ 上限约 66.5°，反射数从 ~115 万降至 ~19 万（~6× 加速）。
"""
import math
import logging
import threading
from typing import List, Tuple, Dict

import numpy as np
from scipy.linalg import inv

from .theoretical_peaks import (
    WAVELENGTH, MAX_HKL, _PLACEHOLDER_SPECIES, _PLACEHOLDER_COORDS
)

logger = logging.getLogger(__name__)

# 线程安全缓存：sg_number -> 允许的 (h,k,l) 列表
_hkl_cache: Dict[int, List[Tuple[int, int, int]]] = {}
_cache_lock = threading.Lock()

# 参考晶格边长（Å）— 使用合理尺寸（实际沸石晶胞通常在5-30Å范围内）
_REF_LATTICE_A = 20.0


def _get_reference_lattice_for_sg(sg_number: int):
    """根据空间群编号返回兼容的参考晶格。
    
    空间群编号 → 晶系 → 标准晶格类型（International Tables for Crystallography）：
    - triclinic (1-2):        a≠b≠c, α≠β≠γ≠90°
    - monoclinic (3-15):      a≠b≠c, α=γ=90°, β≠90°
    - orthorhombic (16-74):   a≠b≠c, α=β=γ=90°
    - tetragonal (75-142):    a=b≠c, α=β=γ=90°
    - trigonal (143-167):     a=b≠c, α=β=90°, γ=120° (六角坐标系)
    - hexagonal (168-194):    a=b≠c, α=β=90°, γ=120°
    - cubic (195-230):        a=b=c, α=β=γ=90°
    """
    from pymatgen.core.lattice import Lattice
    
    if 1 <= sg_number <= 2:
        return Lattice.from_parameters(20.0, 22.0, 25.0, 85.0, 95.0, 100.0)
    elif 3 <= sg_number <= 15:
        return Lattice.from_parameters(20.0, 22.0, 25.0, 90.0, 100.0, 90.0)
    elif 16 <= sg_number <= 74:
        return Lattice.from_parameters(20.0, 22.0, 25.0, 90.0, 90.0, 90.0)
    elif 75 <= sg_number <= 142:
        return Lattice.from_parameters(20.0, 20.0, 25.0, 90.0, 90.0, 90.0)
    elif 143 <= sg_number <= 167:
        return Lattice.from_parameters(20.0, 20.0, 25.0, 90.0, 90.0, 120.0)
    elif 168 <= sg_number <= 194:
        return Lattice.from_parameters(20.0, 20.0, 25.0, 90.0, 90.0, 120.0)
    elif 195 <= sg_number <= 230:
        return Lattice.from_parameters(20.0, 20.0, 20.0, 90.0, 90.0, 90.0)
    else:
        return Lattice.from_parameters(20.0, 22.0, 25.0, 90.0, 90.0, 90.0)


def get_allowed_hkls_for_sg(sg_number: int,
                            max_hkl: int = MAX_HKL,
                            wavelength: float = WAVELENGTH) -> List[Tuple[int, int, int]]:
    """
    获取某空间群在 [-max_hkl, max_hkl] 范围内的所有允许反射 hkl。

    首次调用会构建 pymatgen Structure 并提取允许 hkl，结果缓存。
    后续调用直接返回缓存（与晶胞参数无关）。

    Args:
        sg_number: 空间群编号 (1-230)
        max_hkl: 最大 hkl 指数
        wavelength: 波长（仅用于 XRDCalculator 初始化）

    Returns:
        List[(h, k, l)] 允许反射列表（去重、按 hkl 字典序排序）
    """
    if sg_number in _hkl_cache:
        return _hkl_cache[sg_number]

    with _cache_lock:
        # 双重检查，避免多个线程同时构建
        if sg_number in _hkl_cache:
            return _hkl_cache[sg_number]

        logger.info(f"[Cache] 首次构建 SG={sg_number} 的允许 hkl 列表 (max_hkl={max_hkl})...")

        # 延迟导入，避免循环依赖
        from pymatgen.core.lattice import Lattice
        from pymatgen.core.structure import Structure
        from pymatgen.analysis.diffraction.xrd import XRDCalculator

        # 计算精确的 2θ 上限，只覆盖 max_hkl 范围
        # 对参考立方晶格 a=_REF_LATTICE_A，hkl=(max_hkl,max_hkl,max_hkl) 时：
        #   d = a / sqrt(3*max_hkl²) = a / (max_hkl * sqrt(3))
        #   2θ = 2 * arcsin(λ / (2d))
        d_min_needed = _REF_LATTICE_A / (max_hkl * math.sqrt(3))
        sin_theta_max = wavelength / (2.0 * d_min_needed)
        if sin_theta_max < 1.0:
            two_theta_max_needed = 2.0 * math.degrees(math.asin(sin_theta_max))
            # 加 2° 余量确保边缘 hkl 被包含
            cache_two_theta_max = min(180.0, two_theta_max_needed + 2.0)
        else:
            # 即使 (max_hkl,max_hkl,max_hkl) 也超出 180°，用完整范围
            cache_two_theta_max = 180.0

        logger.info(f"[Cache] SG={sg_number}: 2θ 范围 (1.0, {cache_two_theta_max:.1f}°) "
                    f"(d_min={d_min_needed:.3f}Å)")

        ref_lattice = _get_reference_lattice_for_sg(sg_number)
        structure = Structure.from_spacegroup(
            sg_number, ref_lattice,
            _PLACEHOLDER_SPECIES, _PLACEHOLDER_COORDS,
        )

        # 选择 XRDCalculator
        if abs(wavelength - 1.54056) < 1e-6:
            calc = XRDCalculator(wavelength='CuKa1')
        else:
            calc = XRDCalculator(wavelength=wavelength)

        # 用计算出的 2θ 范围提取 hkl（而非 (1.0, 180.0)，避免计算百万级无用反射）
        pattern = calc.get_pattern(structure, two_theta_range=(1.0, cache_two_theta_max))

        allowed = set()
        for i in range(len(pattern.x)):
            for hkl_dict in pattern.hkls[i]:
                hkl = hkl_dict['hkl']
                h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
                # 过滤到目标 hkl 范围
                if max(abs(h), abs(k), abs(l)) <= max_hkl:
                    allowed.add((h, k, l))

        allowed_sorted = sorted(allowed)
        _hkl_cache[sg_number] = allowed_sorted
        logger.info(f"[Cache] SG={sg_number} 构建完成: {len(allowed_sorted)} 个允许反射")
        return allowed_sorted


def compute_d_and_two_theta(hkl_list: List[Tuple[int, int, int]],
                             a: float, b: float, c: float,
                             alpha: float, beta: float, gamma: float,
                             wavelength: float,
                             two_theta_min: float,
                             two_theta_max: float) -> List[dict]:
    """
    用度规张量从缓存的 hkl 列表计算 d 和 2θ（快速路径）。

    公式：
        G = 度规张量（由晶胞参数构建）
        1/d² = [h,k,l] · G⁻¹ · [h,k,l]ᵀ
        2θ = 2 · arcsin(λ / (2d))

    Args:
        hkl_list: 缓存的 (h,k,l) 列表
        a, b, c: 晶胞边长 (Å)
        alpha, beta, gamma: 晶胞角度 (°)
        wavelength: 波长 (Å)
        two_theta_min, two_theta_max: 2θ 过滤范围

    Returns:
        List[dict]，每个 dict 含 2theta, d, h, k, l, F, rel_I（按 2θ 升序）
    """
    # 构建度规张量
    alpha_r = math.radians(alpha)
    beta_r = math.radians(beta)
    gamma_r = math.radians(gamma)
    G = np.array([
        [a * a,                     a * b * math.cos(gamma_r), a * c * math.cos(beta_r)],
        [a * b * math.cos(gamma_r), b * b,                     b * c * math.cos(alpha_r)],
        [a * c * math.cos(beta_r),  b * c * math.cos(alpha_r),  c * c]
    ])

    try:
        G_inv = inv(G)
    except np.linalg.LinAlgError:
        # 奇异矩阵（极端晶胞参数），返回空
        return []

    rows = []
    for h, k, l in hkl_list:
        hkl = np.array([h, k, l], dtype=float)
        inv_d2 = float(hkl @ G_inv @ hkl)
        if inv_d2 <= 0:
            continue
        d = 1.0 / math.sqrt(inv_d2)
        sin_theta = wavelength / (2.0 * d)
        if sin_theta > 1.0 or sin_theta < -1.0:
            continue
        two_theta = 2.0 * math.degrees(math.asin(sin_theta))
        if two_theta_min <= two_theta <= two_theta_max:
            rows.append({
                '2theta': two_theta,
                'd': d,
                'h': h, 'k': k, 'l': l,
                'F': 1.00,
                'rel_I': 1.0000,
            })

    # 按 2θ 升序（同 2θ 时按 hkl 字典序），与原函数输出一致
    rows.sort(key=lambda r: (r['2theta'], r['h'], r['k'], r['l']))
    return rows


def clear_cache():
    """清空缓存（测试用）"""
    with _cache_lock:
        _hkl_cache.clear()


def get_cache_stats() -> dict:
    """返回缓存统计（调试用）"""
    with _cache_lock:
        return {
            'cached_sg_count': len(_hkl_cache),
            'cached_sg_numbers': sorted(_hkl_cache.keys()),
        }
