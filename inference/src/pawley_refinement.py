# -*- coding: utf-8 -*-
"""
Pawley 精修模块：全谱拟合精修晶胞参数，不依赖结构模型。

技术路线（参考参考算法2移植）：
    1. 使用 PawleyFitter 类执行全谱拟合
    2. 使用 U/V/W 参数化峰宽：FWHM = sqrt(U*tan²θ + V*tanθ + W)
    3. 使用 scipy.special.voigt_profile 实现伪Voigt函数
    4. 背景使用多项式拟合
    5. 同时优化晶胞参数和强度（Pawley方法）
    6. 输出：精修后晶胞参数、峰强度、Rwp、GoF 等指标

参考：
    Pawley, G.S. (1981) J. Appl. Cryst. 14, 36-41
    参考算法：Payley参考算法2.py
"""
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from scipy.optimize import minimize, least_squares
from scipy.special import voigt_profile
from lmfit import Parameters, minimize as lmfit_minimize
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

from .model_predictor import CRYSTAL_SYSTEM_FILL_RULE, CRYSTAL_SYSTEM_TO_REGRESSOR_CONFIG
from .refinement import build_metric_tensor, WAVELENGTH
from .enhanced_hkl_generator import EnhancedHKLGenerator
from .peak_profile import PeakProfile
from .asymmetry_correction import AsymmetryCorrection
from .r_factors import RFactorCalculator
from .background import BackgroundFitter

# =============================================================================
# 峰函数定义
# =============================================================================

def voigt_with_uvw(x, center, intensity, U, V, W):
    """
    使用 U/V/W 参数化的 Voigt 峰函数。
    
    FWHM = sqrt(U * tan²θ + V * tanθ + W)
    这是更物理的峰宽模型，峰宽随角度变化。

    Args:
        x: np.ndarray - 自变量（2θ）
        center: float - 峰中心位置（2θ）
        intensity: float - 峰强度
        U, V, W: float - 峰宽参数

    Returns:
        np.ndarray - 峰函数值
    """
    theta = np.radians(center / 2)
    tan_theta = np.tan(theta)
    fwhm_sq = U * tan_theta**2 + V * tan_theta + W
    if fwhm_sq <= 0:
        fwhm = 0.1
    else:
        fwhm = np.sqrt(fwhm_sq)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gamma = fwhm / 2
    return intensity * voigt_profile(x - center, sigma, gamma)


def poly_background(x, bg_coeffs):
    """
    多项式背景：y = c0 + c1*x + c2*x² + c3*x³ + ...
    
    Args:
        x: np.ndarray - 2θ 值
        bg_coeffs: np.ndarray - 多项式系数 [c0, c1, c2, ...]

    Returns:
        np.ndarray - 背景值
    """
    res = np.zeros_like(x)
    for i, coeff in enumerate(bg_coeffs):
        res += coeff * (x ** i)
    return res


# =============================================================================
# 背景函数（保留旧函数用于兼容）
# =============================================================================

def chebyshev_background(x, coeffs):
    """
    Chebyshev 多项式背景。

    Args:
        x: np.ndarray - 2θ 值（归一化到 [-1, 1]）
        coeffs: np.ndarray - 多项式系数 [c0, c1, c2, ...]

    Returns:
        np.ndarray - 背景值
    """
    x_norm = 2 * (x - x.min()) / (x.max() - x.min()) - 1
    bg = np.zeros_like(x)
    for i, c in enumerate(coeffs):
        bg += c * np.cos(i * np.arccos(x_norm))
    return bg


# =============================================================================
# 生成理论峰位置
# =============================================================================

def generate_hkl_peaks(
    sg_number: int,
    a: float, b: float, c: float,
    alpha: float, beta: float, gamma: float,
    wavelength: float = WAVELENGTH,
    d_min: float = 1.0,
    max_peaks: int = 100,
):
    """
    从空间群和晶胞参数生成所有可能的理论峰位置。

    Args:
        sg_number: int - 空间群编号
        a, b, c, alpha, beta, gamma: float - 晶胞参数
        wavelength: float - X射线波长
        d_min: float - 最小 d 值（用于筛选峰）
        max_peaks: int - 最大峰数

    Returns:
        list[dict]: [{'hkl': (h,k,l), 'd': float, '2theta': float}, ...]
    """
    try:
        lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
        structure = Structure.from_spacegroup(
            sg_number, lattice,
            ['Si'], [[0.0, 0.0, 0.0]],
        )
        calc = XRDCalculator(wavelength=wavelength)
        pattern = calc.get_pattern(structure, scaled=True, two_theta_range=(0, 90))

        peaks = []
        for i, (two_theta, hkls, d) in enumerate(zip(pattern.x, pattern.hkls, pattern.d_hkls)):
            if d >= d_min and len(peaks) < max_peaks:
                # 取第一个 hkl（通常是最强的）
                if hkls and isinstance(hkls[0], dict) and 'h' in hkls[0]:
                    hkl = (hkls[0]['h'], hkls[0]['k'], hkls[0]['l'])
                elif hkls and isinstance(hkls[0], (tuple, list)) and len(hkls[0]) >= 3:
                    hkl = tuple(hkls[0][:3])
                else:
                    hkl = (0, 0, 0)
                peaks.append({
                    'hkl': hkl,
                    'd': float(d),
                    '2theta': float(two_theta),
                })

        return peaks

    except Exception as e:
        print(f"[Pawley] 生成理论峰失败: {e}")
        return []


# =============================================================================
# Pawley 精修核心
# =============================================================================

def pawley_refine(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    sg_number: int,
    initial_params: dict,
    crystal_system: str,
    wavelength: float = WAVELENGTH,
    d_min: float = 1.0,
    max_peaks: int = 50,
    background_degree: int = 3,
    max_iterations: int = 150,
):
    """
    执行 Pawley 精修（基于参考算法2移植）。

    改进点：
        1. 使用 PawleyFitter 类执行全谱拟合
        2. 使用 U/V/W 参数化峰宽：FWHM = sqrt(U*tan²θ + V*tanθ + W)
        3. 使用 scipy.special.voigt_profile 实现伪Voigt函数
        4. 背景使用多项式拟合
        5. 同时优化晶胞参数和强度（Pawley方法）
        6. 支持不对称校正

    Args:
        x_raw: np.ndarray - 实验谱图 2θ 值
        y_raw: np.ndarray - 实验谱图强度值
        sg_number: int - 空间群编号
        initial_params: dict - 初始晶胞参数 {'a', 'b', 'c', 'alpha', 'beta', 'gamma'}
        crystal_system: str - 晶系名称
        wavelength: float - X射线波长
        d_min: float - 最小 d 值
        max_peaks: int - 最大拟合峰数
        background_degree: int - 背景多项式阶数
        max_iterations: int - 最大迭代次数

    Returns:
        dict: {
            'refined_params': dict,
            'peak_intensities': np.ndarray,
            'peak_fwhms': np.ndarray,
            'background_coeffs': np.ndarray,
            'fitted_spectrum': np.ndarray,
            'rwp': float,
            'goff': float,
            'chi2': float,
            'n_peaks': int,
            'peaks_info': list[dict],
            'converged': bool,
            'message': str,
        }
    """
    x_min, x_max = x_raw.min(), x_raw.max()
    mask = (x_raw >= x_min + 2) & (x_raw <= x_max - 2)
    x = x_raw[mask]
    y = y_raw[mask]

    try:
        fitter = PawleyFitter()
        
        fitter.wavelength = wavelength
        fitter.hkl_generator.wavelength = wavelength
        
        result = fitter.fit(
            two_theta=x,
            intensity=y,
            space_group=sg_number,
            initial_cell_params=initial_params,
            max_hkl=max_peaks,
            max_iterations=max_iterations,
            optimize_profile_params=True,
            profile_optimization_freq=50,
            cell_param_optimization_freq=100
        )
        
        refined_params = result['optimized_cell_params']
        zero_shift = result['optimized_zero_shift']
        hkl_list = result['hkl_list']
        intensities = result['intensities']
        calculated_pattern = result['calculated_pattern']
        background = result['background']
        r_factors = result['r_factors']
        
        n_peaks = len(hkl_list)
        
        refined_positions = []
        for h, k, l, d, two_theta_theoretical in hkl_list:
            refined_positions.append(two_theta_theoretical + zero_shift)
        
        U = fitter.peak_profile.U
        V = fitter.peak_profile.V
        W = fitter.peak_profile.W
        
        fwhms = []
        for pos in refined_positions:
            theta = np.radians(pos / 2)
            tan_theta = np.tan(theta)
            fwhm_sq = U * tan_theta**2 + V * tan_theta + W
            if fwhm_sq <= 0:
                fwhm = 0.1
            else:
                fwhm = np.sqrt(fwhm_sq)
            fwhms.append(fwhm)
        fwhms = np.array(fwhms)
        
        peaks_info = []
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(hkl_list):
            peaks_info.append({
                'hkl': [int(h), int(k), int(l)],
                'd': float(d),
                '2theta': float(two_theta_theoretical + zero_shift),
                'intensity': float(intensities[i]) if i < len(intensities) else 0.0,
                'fwhm': float(fwhms[i]) if i < len(fwhms) else 0.0,
            })

        result_dict = {
            'refined_params': refined_params,
            'zero_shift': zero_shift,
            'peak_intensities': intensities,
            'peak_fwhms': fwhms,
            'background_coeffs': [],
            'fitted_spectrum': calculated_pattern,
            'refined_positions': refined_positions,
            'x_fit': x,
            'y_exp': y,
            'rwp': r_factors['Rwp'],
            'goff': r_factors['GoF'],
            'chi2': r_factors['chi2'],
            'n_peaks': n_peaks,
            'peaks_info': peaks_info,
            'converged': True,
            'message': 'Pawley 精修完成',
            'background': background,
        }
        
        return _clean_numpy_types(result_dict)

    except Exception as e:
        import traceback
        print(f"[Pawley] 精修异常: {e}")
        traceback.print_exc()
        
        error_result = {
            'refined_params': initial_params,
            'zero_shift': 0.0,
            'peak_intensities': [],
            'peak_fwhms': [],
            'background_coeffs': [],
            'fitted_spectrum': y,
            'refined_positions': [],
            'x_fit': x,
            'y_exp': y,
            'rwp': float('nan'),
            'goff': float('nan'),
            'chi2': float('nan'),
            'n_peaks': 0,
            'peaks_info': [],
            'converged': False,
            'message': f'Pawley 精修失败: {str(e)}',
        }
        
        return _clean_numpy_types(error_result)


# =============================================================================
# PawleyFitter 类（参考参考算法2移植）
# =============================================================================

class PawleyFitter:
    """
    Pawley全谱拟合器
    同时优化晶胞参数和强度的全谱拟合方法
    """
    
    def __init__(self):
        self.hkl_generator = EnhancedHKLGenerator()
        self.peak_profile = PeakProfile()
        self.asymmetry = AsymmetryCorrection()
        self.r_factor_calc = RFactorCalculator()
        self.bg_fitter = BackgroundFitter()
        
        self.intensities = None
        self.hkl_list = None
        self.optimized_cell_params = None
        self.optimized_zero_shift = 0.0
        self.calculated_pattern = None
        self.residual = None
        self.wavelength = WAVELENGTH
        
    def fit(self, 
            two_theta: np.ndarray,
            intensity: np.ndarray,
            space_group: int,
            initial_cell_params: Dict,
            max_hkl: int = 10,
            max_iterations: int = 150,
            optimize_profile_params: bool = True,
            profile_optimization_freq: int = 50,
            cell_param_optimization_freq: int = 100) -> Dict:
        """
        执行Pawley全谱拟合
        
        参数:
            two_theta: 2θ角度数组（度）
            intensity: 强度数组
            space_group: 空间群编号（1-230）
            initial_cell_params: 初始晶胞参数
            max_hkl: 最大HKL指数
            max_iterations: 最大迭代次数（默认240）
            optimize_profile_params: 是否优化峰形参数
            profile_optimization_freq: 峰形参数优化频率（默认50）
            cell_param_optimization_freq: 晶胞参数优化频率（默认100）
            
        返回:
            dict: 拟合结果
        """
        print("=" * 80)
        print("Pawley全谱拟合")
        print("=" * 80)
        
        print("\n步骤1: 计算背景...")
        background = self.bg_fitter.fit_background(two_theta, intensity)
        print(f"  ✓ 背景计算完成")
        
        print("\n步骤2: 生成HKL反射列表...")
        two_theta_range = (float(np.min(two_theta)), float(np.max(two_theta)))
        self.hkl_list = self.hkl_generator.generate_hkl_list(
            space_group, initial_cell_params, two_theta_range, max_hkl
        )
        print(f"  ✓ 生成 {len(self.hkl_list)} 个HKL反射")
        
        print("\n步骤3: 初始化峰形参数...")
        self._initialize_profile_params()
        print(f"  ✓ 峰形参数初始化完成: U={self.peak_profile.U:.4f}, V={self.peak_profile.V:.4f}, W={self.peak_profile.W:.4f}, eta={self.peak_profile.eta:.4f}, H={self.asymmetry.H:.4f}, L={self.asymmetry.L:.4f}")
        
        print("\n步骤4: 初始化峰强度...")
        self.intensities = self._initialize_intensities(two_theta, intensity - background, self.hkl_list)
        print(f"  ✓ 初始化 {len(self.intensities)} 个峰强度")
        print(f"  ✓ 强度范围: {np.min(self.intensities):.4f} - {np.max(self.intensities):.4f}")
        
        print(f"\n步骤5: Pawley全谱拟合（{max_iterations}次迭代）...")
        self.optimized_cell_params = initial_cell_params.copy()
        self.optimized_zero_shift = 0.0
        iterations = self._perform_pawley_fitting(
            two_theta, intensity, background, space_group,
            max_iterations, max_hkl, two_theta_range,
            optimize_profile_params, profile_optimization_freq,
            cell_param_optimization_freq
        )
        
        print("\n步骤6: 计算R因子...")
        n_params = 6 + 1 + 3 + 1 + 2  # cell(6) + zero_shift(1) + UVW(3) + eta(1) + H/L(2)
        r_factors = self.r_factor_calc.calculate(intensity - background, self.calculated_pattern, n_params=n_params)
        
        return {
            'optimized_cell_params': self.optimized_cell_params,
            'optimized_zero_shift': self.optimized_zero_shift,
            'hkl_list': self.hkl_list,
            'intensities': self.intensities,
            'calculated_pattern': self.calculated_pattern,
            'residual': self.residual,
            'r_factors': r_factors,
            'background': background,
            'iterations': iterations,
            'success': True
        }
    
    def _initialize_profile_params(self):
        self.peak_profile.U = 0.005
        self.peak_profile.V = 0.01
        self.peak_profile.W = 0.005
        self.peak_profile.eta = 0.3
        self.asymmetry.H = 0.01
        self.asymmetry.L = 0.01
    
    def _initialize_intensities(self, two_theta: np.ndarray, intensity: np.ndarray,
                               hkl_list) -> np.ndarray:
        intensities = np.zeros(len(hkl_list))

        for i, (h, k, l, d, two_theta_theoretical) in enumerate(hkl_list):
            idx = np.argmin(np.abs(two_theta - two_theta_theoretical))
            window = 3
            start = max(0, idx - window)
            end = min(len(intensity), idx + window + 1)
            
            if end > start:
                bg_level = min(intensity[start], intensity[end-1])
                peak_height = np.median(intensity[start:end]) - bg_level
                intensities[i] = max(0, peak_height)
            else:
                intensities[i] = 0

        self.peak_profile.set_params(self.peak_profile.U, self.peak_profile.V, 
                                    self.peak_profile.W, self.peak_profile.eta)
        
        calculated_pattern = np.zeros_like(two_theta)
        peak_heights = np.zeros(len(hkl_list))
        
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(hkl_list):
            peak = self.peak_profile.pseudo_voigt(two_theta, two_theta_theoretical, 1.0)
            peak_heights[i] = np.max(peak)
            calculated_pattern += intensities[i] * peak
        
        observed_sum = np.sum(intensity)
        calculated_sum = np.sum(calculated_pattern)

        if calculated_sum > 0:
            scale_factor = observed_sum / calculated_sum
            self.intensities = intensities * scale_factor
        else:
            self.intensities = intensities.copy()

        return self.intensities.copy()
    
    def _perform_pawley_fitting(self,
                                two_theta: np.ndarray,
                                intensity: np.ndarray,
                                background: np.ndarray,
                                space_group: int,
                                max_iterations: int,
                                max_hkl: int,
                                two_theta_range,
                                optimize_profile_params: bool,
                                profile_optimization_freq: int,
                                cell_param_optimization_freq: int) -> int:
        self.calculated_pattern = self._calculate_pattern(two_theta)
        prev_intensities = self.intensities.copy()
        
        for iteration in range(max_iterations):
            residual = intensity - background - self.calculated_pattern
            
            self._update_intensities(two_theta, residual, iteration)
            
            self.calculated_pattern = self._calculate_pattern(two_theta)
            
            if (iteration + 1) % cell_param_optimization_freq == 0:
                self._optimize_cell_parameters(
                    two_theta, intensity, background, 
                    space_group, max_hkl, two_theta_range
                )
                self.calculated_pattern = self._calculate_pattern(two_theta)
                prev_intensities = self.intensities.copy()
            
            if optimize_profile_params and (iteration + 1) % profile_optimization_freq == 0:
                self._update_profile_params(two_theta, intensity, background, self.calculated_pattern)
                self.calculated_pattern = self._calculate_pattern(two_theta)

            if (iteration + 1) % 10 == 0:
                observed_total = np.sum(intensity - background)
                calculated_total = np.sum(self.calculated_pattern)
                if calculated_total > 0:
                    scale_factor = observed_total / calculated_total
                    adjustment = 1.0 + 0.2 * (scale_factor - 1.0)
                    self.intensities *= adjustment

            if (iteration + 1) % 100 == 0 or (iteration + 1) == max_iterations:
                residual = intensity - background - self.calculated_pattern
                rwp = _compute_unweighted_rwp(intensity - background, self.calculated_pattern) * 100
                max_int = np.max(self.intensities)
                mean_int = np.mean(self.intensities)
                obs_max = np.max(intensity - background)
                obs_mean = np.mean(intensity - background)
                print(f"  迭代 {iteration + 1}/{max_iterations}: Rwp={rwp:.2f}%, 最大峰={max_int:.2f}(观测:{obs_max:.2f}), 平均峰={mean_int:.4f}(观测:{obs_mean:.4f})")
            
            intensity_change = np.mean(np.abs(self.intensities - prev_intensities))
            if iteration > 200 and intensity_change < 0.0005:
                print(f"  收敛：强度变化 < 0.0005，提前停止迭代")
                break
            
            prev_intensities = self.intensities.copy()
        
        self.residual = intensity - background - self.calculated_pattern
        
        return iteration + 1
    
    def _update_intensities(self, two_theta: np.ndarray, residual: np.ndarray, iteration: int):
        if len(self.hkl_list) != len(self.intensities):
            print(f"  警告：HKL列表长度({len(self.hkl_list)})与强度数组长度({len(self.intensities)})不一致，重新初始化强度")
            self.intensities = self._initialize_intensities(two_theta, residual + self.calculated_pattern, self.hkl_list)
            return
        
        if iteration < 100:
            damping_factor = 0.15
        elif iteration < 300:
            damping_factor = 0.10
        elif iteration < 600:
            damping_factor = 0.06
        else:
            damping_factor = 0.03
        
        old_intensities = self.intensities.copy()
        
        peak_matrix = np.zeros((len(two_theta), len(self.hkl_list)))
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
            x0 = two_theta_theoretical + self.optimized_zero_shift
            peak_matrix[:, i] = self.peak_profile.pseudo_voigt(two_theta, x0, 1.0)
            peak_matrix[:, i] = self.asymmetry.apply_correction(peak_matrix[:, i], two_theta)
        
        numerator = np.sum(residual[:, np.newaxis] * peak_matrix, axis=0)
        denominator = np.sum(peak_matrix ** 2, axis=0)
        
        valid_mask = denominator > 1e-10
        delta_I = np.zeros_like(self.intensities)
        delta_I[valid_mask] = numerator[valid_mask] / denominator[valid_mask]
        
        self.intensities += damping_factor * delta_I
        
        self.intensities = np.maximum(self.intensities, 0.0)
        
        # if len(self.intensities) > 0:
        #     max_intensity = np.percentile(self.intensities, 95)
        #     self.intensities = np.minimum(self.intensities, max_intensity)
        
        # if np.sum(self.intensities) > 0:
        #     self.intensities = self.intensities / np.sum(self.intensities)
    
    def _optimize_cell_parameters(self,
                                  two_theta: np.ndarray,
                                  intensity: np.ndarray,
                                  background: np.ndarray,
                                  space_group: int,
                                  max_hkl: int,
                                  two_theta_range):
        def objective(params):
            a, b, c, alpha, beta, gamma, zero_shift = params
            
            cs = self._detect_crystal_system(space_group)
            a, b, c, alpha, beta, gamma = self._apply_symmetry_constraints(
                a, b, c, alpha, beta, gamma, cs, space_group
            )
            
            temp_cell_params = {
                'a': a, 'b': b, 'c': c,
                'alpha': alpha, 'beta': beta, 'gamma': gamma
            }
            
            temp_hkl_list = self.hkl_generator.generate_hkl_list(
                space_group, temp_cell_params, two_theta_range, max_hkl
            )
            
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(temp_hkl_list):
                x0 = two_theta_theoretical + zero_shift
                intensity_val = self.intensities[i] if i < len(self.intensities) else self.intensities[-1]
                peak = self.peak_profile.pseudo_voigt(two_theta, x0, intensity_val)
                peak = self.asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            residual = intensity - background - temp_pattern
            rwp = _compute_unweighted_rwp(intensity - background, temp_pattern)
            
            return rwp
        
        initial_params = [
            self.optimized_cell_params['a'],
            self.optimized_cell_params['b'],
            self.optimized_cell_params['c'],
            self.optimized_cell_params['alpha'],
            self.optimized_cell_params['beta'],
            self.optimized_cell_params['gamma'],
            self.optimized_zero_shift
        ]
        
        crystal_system = self._detect_crystal_system(space_group)
        
        bounds = [
            (0.1, 100.0),   # a
            (0.1, 100.0),   # b
            (0.1, 100.0),   # c
            (10.0, 180.0),  # alpha
            (10.0, 180.0),  # beta
            (10.0, 180.0),  # gamma
            (-1.0, 1.0)     # zero_shift
        ]
        
        result = minimize(
            objective,
            initial_params,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 100}
        )
        
        if result.success:
            a, b, c, alpha, beta, gamma, zero_shift = result.x
            
            crystal_system = self._detect_crystal_system(space_group)
            a, b, c, alpha, beta, gamma = self._apply_symmetry_constraints(
                a, b, c, alpha, beta, gamma, crystal_system, space_group
            )
            
            self.optimized_cell_params = {
                'a': a,
                'b': b,
                'c': c,
                'alpha': alpha,
                'beta': beta,
                'gamma': gamma
            }
            self.optimized_zero_shift = zero_shift
            
            self.hkl_list = self.hkl_generator.generate_hkl_list(
                space_group, self.optimized_cell_params, two_theta_range, max_hkl
            )
            
            current_intensity_ratio = self.intensities / np.sum(self.intensities) if np.sum(self.intensities) > 0 else None
            
            self.intensities = self._initialize_intensities(two_theta, intensity - background, self.hkl_list)
            
            if current_intensity_ratio is not None and len(self.intensities) == len(current_intensity_ratio):
                self.intensities = 0.5 * self.intensities + 0.5 * current_intensity_ratio * np.sum(self.intensities)
            
            print(f"    ✓ 晶胞参数优化: a={a:.5f}, b={b:.5f}, c={c:.5f}, " +
                  f"α={alpha:.2f}°, β={beta:.2f}°, γ={gamma:.2f}°, zero_shift={zero_shift:.4f}°, HKL数量={len(self.hkl_list)}")
            print(f"    ✓ 晶系对称性约束已应用: {crystal_system}")
    
    def _update_profile_params(self, two_theta: np.ndarray, intensity: np.ndarray, 
                              background: np.ndarray, calculated_pattern: np.ndarray):
        def objective_uvw(x):
            U, V, W = x
            temp_profile = PeakProfile()
            temp_profile.set_params(U, V, W, self.peak_profile.eta)
            
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = temp_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                peak = self.asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            residual = intensity - background - temp_pattern
            rwp = _compute_unweighted_rwp(intensity - background, temp_pattern)
            
            return rwp
        
        x0_uvw = [self.peak_profile.U, self.peak_profile.V, self.peak_profile.W]
        bounds_uvw = [
            (0.001, 0.1),
            (0.001, 0.1),
            (0.001, 0.1)
        ]
        
        print(f"    峰形参数优化开始: U={self.peak_profile.U:.4f}, V={self.peak_profile.V:.4f}, W={self.peak_profile.W:.4f}, eta={self.peak_profile.eta:.4f}")
        
        try:
            result_uvw = minimize(objective_uvw, x0_uvw, bounds=bounds_uvw, 
                                 method='L-BFGS-B', options={'maxiter': 30, 'ftol': 1e-6})
            if result_uvw.success:
                self.peak_profile.U = result_uvw.x[0]
                self.peak_profile.V = result_uvw.x[1]
                self.peak_profile.W = result_uvw.x[2]
                print(f"    ✓ UVW优化完成: U={self.peak_profile.U:.4f}, V={self.peak_profile.V:.4f}, W={self.peak_profile.W:.4f}")
        except:
            print(f"    UVW优化失败，保持原值")
        
        def objective_eta(x):
            eta = x[0]
            temp_profile = PeakProfile()
            temp_profile.set_params(self.peak_profile.U, self.peak_profile.V, 
                                 self.peak_profile.W, eta)
            
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = temp_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                peak = self.asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            residual = intensity - background - temp_pattern
            rwp = _compute_unweighted_rwp(intensity - background, temp_pattern)
            
            return rwp
        
        x0_eta = [self.peak_profile.eta]
        bounds_eta = [(0.1, 0.7)]
        
        try:
            result_eta = minimize(objective_eta, x0_eta, bounds=bounds_eta, 
                                 method='L-BFGS-B', options={'maxiter': 20, 'ftol': 1e-6})
            if result_eta.success:
                self.peak_profile.eta = result_eta.x[0]
                print(f"    ✓ eta优化完成: eta={self.peak_profile.eta:.4f}")
        except:
            print(f"    eta优化失败，保持原值")
        
        def objective_H(x):
            H = x[0]
            temp_asymmetry = AsymmetryCorrection()
            temp_asymmetry.set_params(H=H, L=self.asymmetry.L)
            
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = self.peak_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                peak = temp_asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            residual = intensity - background - temp_pattern
            rwp = _compute_unweighted_rwp(intensity - background, temp_pattern)
            
            return rwp
        
        x0_H = [self.asymmetry.H]
        bounds_H = [(0.0, 0.1)]
        
        try:
            result_H = minimize(objective_H, x0_H, bounds=bounds_H, 
                               method='L-BFGS-B', options={'maxiter': 20, 'ftol': 1e-6})
            if result_H.success:
                self.asymmetry.H = result_H.x[0]
                print(f"    ✓ H优化完成: H={self.asymmetry.H:.4f}")
        except:
            print(f"    H优化失败，保持原值")
        
        def objective_L(x):
            L = x[0]
            temp_asymmetry = AsymmetryCorrection()
            temp_asymmetry.set_params(H=self.asymmetry.H, L=L)
            
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = self.peak_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                peak = temp_asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            residual = intensity - background - temp_pattern
            rwp = _compute_unweighted_rwp(intensity - background, temp_pattern)
            
            return rwp
        
        x0_L = [self.asymmetry.L]
        bounds_L = [(0.0, 0.1)]
        
        try:
            result_L = minimize(objective_L, x0_L, bounds=bounds_L, 
                               method='L-BFGS-B', options={'maxiter': 20, 'ftol': 1e-6})
            if result_L.success:
                self.asymmetry.L = result_L.x[0]
                print(f"    ✓ L优化完成: L={self.asymmetry.L:.4f}")
        except:
            print(f"    L优化失败，保持原值")
        
        print(f"    峰形参数优化结束: U={self.peak_profile.U:.4f}, V={self.peak_profile.V:.4f}, W={self.peak_profile.W:.4f}, eta={self.peak_profile.eta:.4f}, H={self.asymmetry.H:.4f}, L={self.asymmetry.L:.4f}")
    
    def _detect_crystal_system(self, space_group: int) -> str:
        if space_group >= 195 and space_group <= 230:
            return 'cubic'
        elif space_group >= 168 and space_group <= 194:
            return 'hexagonal'
        elif space_group >= 143 and space_group <= 167:
            return 'trigonal'
        elif space_group >= 75 and space_group <= 142:
            return 'tetragonal'
        elif space_group >= 16 and space_group <= 74:
            return 'orthorhombic'
        elif space_group >= 3 and space_group <= 15:
            return 'monoclinic'
        else:
            return 'triclinic'
    
    def _apply_symmetry_constraints(self, a: float, b: float, c: float, 
                                  alpha: float, beta: float, gamma: float,
                                  crystal_system: str, space_group: int):
        alpha_rad = np.radians(alpha)
        beta_rad = np.radians(beta)
        gamma_rad = np.radians(gamma)
        
        if crystal_system == 'cubic':
            a = b = c = (a + b + c) / 3
            alpha = beta = gamma = 90.0
            print(f"      立方晶系约束: a=b=c={a:.5f}, α=β=γ=90.0°")
            
        elif crystal_system == 'tetragonal':
            a = b = (a + b) / 2
            alpha = beta = gamma = 90.0
            print(f"      四方晶系约束: a=b={a:.5f}, c={c:.5f}, α=β=γ=90.0°")
            
        elif crystal_system == 'hexagonal':
            a = b = (a + b) / 2
            alpha = beta = 90.0
            gamma = 120.0
            print(f"      六方晶系约束: a=b={a:.5f}, c={c:.5f}, α=β=90.0°, γ=120.0°")
            
        elif crystal_system == 'trigonal':
            if space_group in [146, 148, 155, 160, 161]:
                a = b = c = (a + b + c) / 3
                alpha = beta = gamma = (alpha + beta + gamma) / 3
                print(f"      三方晶系（菱面体）约束: a=b=c={a:.5f}, α=β=γ={alpha:.2f}°")
            else:
                a = b = (a + b) / 2
                alpha = beta = 90.0
                gamma = 120.0
                print(f"      三方晶系（六方）约束: a=b={a:.5f}, c={c:.5f}, α=β=90.0°, γ=120.0°")
            
        elif crystal_system == 'orthorhombic':
            alpha = beta = gamma = 90.0
            print(f"      正交晶系约束: a={a:.5f}, b={b:.5f}, c={c:.5f}, α=β=γ=90.0°")
            
        elif crystal_system == 'monoclinic':
            alpha = 90.0
            gamma = 90.0
            if beta <= 90.0:
                beta = 90.1
            print(f"      单斜晶系约束: a={a:.5f}, b={b:.5f}, c={c:.5f}, α=γ=90.0°, β={beta:.2f}°（b轴为唯一轴）")
            
        elif crystal_system == 'triclinic':
            print(f"      三斜晶系: 无对称性约束")
        
        else:
            print(f"      未知晶系，不应用约束")
        
        return a, b, c, alpha, beta, gamma
    
    def _calculate_pattern(self, two_theta: np.ndarray) -> np.ndarray:
        pattern = np.zeros_like(two_theta)
        
        if self.intensities is None or len(self.hkl_list) != len(self.intensities):
            print(f"  警告：HKL列表长度({len(self.hkl_list)})与强度数组长度({len(self.intensities) if self.intensities is not None else 'None'})不一致")
            return pattern
        
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
            x0 = two_theta_theoretical + self.optimized_zero_shift
            peak = self.peak_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
            peak = self.asymmetry.apply_correction(peak, two_theta)
            pattern += peak
        
        return pattern
    
    def save_results(self, output_dir):
        from pathlib import Path
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        hkl_data = []
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
            hkl_data.append({
                'Peak_No': i + 1,
                'h': h,
                'k': k,
                'l': l,
                'd_spacing': d,
                '2theta_theoretical': two_theta_theoretical + self.optimized_zero_shift,
                'Intensity': self.intensities[i]
            })
        
        hkl_df = pd.DataFrame(hkl_data)
        hkl_df.to_csv(output_dir / 'Pawley_peaks.csv', index=False)
        
        summary = {
            'Parameter': ['a', 'b', 'c', 'alpha', 'beta', 'gamma', 'zero_shift'],
            'Value': [
                self.optimized_cell_params['a'],
                self.optimized_cell_params['b'],
                self.optimized_cell_params['c'],
                self.optimized_cell_params['alpha'],
                self.optimized_cell_params['beta'],
                self.optimized_cell_params['gamma'],
                self.optimized_zero_shift
            ]
        }
        
        summary_df = pd.DataFrame(summary)
        summary_df.to_csv(output_dir / 'Pawley_summary.csv', index=False)
        
        print(f"\n结果已保存到: {output_dir}")


# =============================================================================
# 批量 Pawley 精修
# =============================================================================

def _compute_weighted_rwp(observed: np.ndarray, calculated: np.ndarray) -> float:
    """
    计算加权 Rwp（Poisson 加权 w_i = 1/y_obs,i，带相对阈值防除零）。

    标准 Rietveld 定义：
        Rwp = sqrt( Σ w_i·(y_obs - y_calc)² / Σ w_i·y_obs² )

    阈值 = max(0.10 * max_obs, 1.0)，防止低强度区域权重爆炸。

    参数:
        observed: 观测强度（已减背景）
        calculated: 计算强度
    返回:
        float: Rwp 值（0-1 之间的小数，非百分比）
    """
    obs = np.asarray(observed)
    calc = np.asarray(calculated)
    residual = obs - calc
    obs_threshold = max(0.10 * np.max(obs), 1.0)
    weights = 1.0 / np.maximum(obs, obs_threshold)
    weighted_residual = np.sum(weights * residual ** 2)
    weighted_obs = np.sum(weights * obs ** 2)
    if weighted_obs <= 0:
        return 1.0
    return np.sqrt(weighted_residual / weighted_obs)


def _compute_unweighted_rwp(observed: np.ndarray, calculated: np.ndarray) -> float:
    """
    计算未加权 Rwp（用于优化目标函数，避免低强度区域过度加权）。

        Rwp_unweighted = sqrt( Σ (y_obs - y_calc)² / Σ y_obs² )

    参数:
        observed: 观测强度（已减背景）
        calculated: 计算强度
    返回:
        float: Rwp 值（0-1 之间的小数，非百分比）
    """
    obs = np.asarray(observed)
    calc = np.asarray(calculated)
    residual = obs - calc
    obs_sq_sum = np.sum(obs ** 2)
    if obs_sq_sum <= 0:
        return 1.0
    return np.sqrt(np.sum(residual ** 2) / obs_sq_sum)


def _clean_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: _clean_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_clean_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _clean_numpy_types(obj.tolist())
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def pawley_refine_all_candidates(
    top5_with_refinement: list,
    raw_data: pd.DataFrame,
    wavelength: float = WAVELENGTH,
    d_min: float = 1.0,
    max_peaks: int = 50,
    output_dir: str = None,
    base_name: str = None,
):
    """
    对所有候选执行 Pawley 精修。

    Args:
        top5_with_refinement: list - 来自 refine_all_candidates 的结果
        raw_data: pd.DataFrame - 原始谱图数据
        wavelength: float - X射线波长
        d_min: float - 最小 d 值
        max_peaks: int - 最大拟合峰数
        output_dir: str - 输出目录
        base_name: str - 文件名前缀

    Returns:
        list: 每个 candidate 增加 'pawley' 字段
    """
    x_raw = raw_data['2theta'].values
    y_raw = raw_data['intensity'].values

    results = []

    for cand in top5_with_refinement:
        pawley_results = []

        for ref in cand.get('refinement', []):
            sg_num = ref['sg_num']
            refined_params = ref['refined_params']
            crystal_system = cand['crystal_system']

            if refined_params is None:
                skip_result = {
                    'sg_num': sg_num,
                    'sg_name': ref['sg_name'],
                    'eg_num': cand['eg_num'],
                    'eg_label': cand['eg_label'],
                    'rank': cand['rank'],
                    'refined_params': None,
                    'zero_shift': 0.0,
                    'rwp': float('nan'),
                    'goff': float('nan'),
                    'chi2': float('nan'),
                    'n_peaks': 0,
                    'converged': False,
                    'message': 'Skipped: no refined params',
                    'peak_intensities': [],
                    'peak_fwhms': [],
                    'background_coeffs': [],
                    'fitted_spectrum': [],
                    'refined_positions': [],
                    'x_fit': [],
                    'y_exp': [],
                    'peaks_info': [],
                    'background': [],
                }
                pawley_results.append(_clean_numpy_types(skip_result))
                continue

            pawley_result = pawley_refine(
                x_raw, y_raw,
                sg_num,
                refined_params,
                crystal_system,
                wavelength=wavelength,
                d_min=d_min,
                max_peaks=max_peaks,
            )

            pawley_result['sg_num'] = int(sg_num)
            pawley_result['sg_name'] = ref['sg_name']
            pawley_result['eg_num'] = cand['eg_num']
            pawley_result['eg_label'] = cand['eg_label']
            pawley_result['rank'] = int(cand['rank'])

            pawley_results.append(pawley_result)

        cand_copy = _clean_numpy_types(dict(cand))
        cand_copy['pawley'] = pawley_results
        results.append(cand_copy)

    results = _clean_numpy_types(results)

    # 保存结果
    if output_dir and base_name:
        pawley_dir = os.path.join(output_dir, 'pawley')
        os.makedirs(pawley_dir, exist_ok=True)

        for cand in results:
            for pawley in cand.get('pawley', []):
                if pawley['converged']:
                    csv_name = f"{base_name}_rank{cand['rank']}_sg{pawley['sg_num']}_pawley.csv"

                    # 保存拟合谱图
                    y_exp = np.array(pawley['y_exp'])
                    y_calc = np.array(pawley['fitted_spectrum'])
                    df = pd.DataFrame({
                        '2theta': pawley['x_fit'],
                        'y_exp': y_exp,
                        'y_calc': y_calc,
                        'residual': y_exp - y_calc,
                    })
                    csv_path = os.path.join(pawley_dir, csv_name)
                    df.to_csv(csv_path, index=False)

                    # 保存峰信息
                    peaks_df = pd.DataFrame({
                        'h': [p['hkl'][0] for p in pawley['peaks_info']],
                        'k': [p['hkl'][1] for p in pawley['peaks_info']],
                        'l': [p['hkl'][2] for p in pawley['peaks_info']],
                        'd': [p['d'] for p in pawley['peaks_info']],
                        '2theta_initial': [p['2theta'] for p in pawley['peaks_info']],
                        '2theta_refined': pawley['refined_positions'],
                        'intensity': pawley['peak_intensities'],
                        'fwhm': pawley['peak_fwhms'],
                    })
                    peaks_csv = os.path.join(pawley_dir, f"{base_name}_rank{cand['rank']}_sg{pawley['sg_num']}_pawley_peaks.csv")
                    peaks_df.to_csv(peaks_csv, index=False)

                    # 写 SHELX .hkl
                    from .shelx_export import df_to_shelx_hkl
                    shelx_path = os.path.splitext(peaks_csv)[0] + '.hkl'
                    df_to_shelx_hkl(
                        peaks_df, shelx_path,
                        hkl_source='columns',
                        f2_col='intensity',
                        sigma_default=1.0,
                        matched_only=False,
                    )

    return results


# =============================================================================
# 自测
# =============================================================================

if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from src.data_loader import load_xyd
    from src.peak_extraction import extract_peaks
    from src.model_predictor import XRDIndexingPredictor
    from src.theoretical_peaks import compute_theoretical_peaks_for_top5
    from src.hkl_assignment import assign_hkl_for_top5
    from src.refinement import refine_all_candidates

    # 测试文件
    xyd_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                            'SimXRD_IZA', 'SimXRD_IZA', 'AST_xrd.xyd')

    if not os.path.exists(xyd_path):
        print(f"测试文件不存在: {xyd_path}")
        sys.exit(1)

    print(f"测试文件: {xyd_path}")

    # 加载和处理
    raw_data = load_xyd(xyd_path)
    x, y = raw_data['2theta'].values, raw_data['intensity'].values

    peaks_df = extract_peaks(x, y)
    print(f"寻到 {len(peaks_df)} 个峰")

    # 推理
    predictor = XRDIndexingPredictor()
    top5 = predictor.predict(peaks_df, top_k=1, min_probability=0.0)

    if len(top5) == 0:
        print("无候选")
        sys.exit(1)

    print(f"\n候选: EG{top5[0]['eg_num']}, CS={top5[0]['crystal_system']}")
    print(f"初始参数: {top5[0]['cell_params_initial']}")

    # 理论峰和hkl标定
    top5_theo = compute_theoretical_peaks_for_top5(top5)
    top5_hkl = assign_hkl_for_top5(top5_theo, peaks_df)
    top5_ref = refine_all_candidates(top5_hkl, peaks_df)

    # Pawley 精修
    print("\n=== Pawley 精修 ===")
    top5_pawley = pawley_refine_all_candidates(top5_ref, raw_data)

    for cand in top5_pawley:
        for pawley in cand.get('pawley', []):
            print(f"\nSG={pawley['sg_num']} ({pawley['sg_name']})")
            print(f"  收敛: {pawley['converged']}")
            print(f"  精修参数: {pawley['refined_params']}")
            print(f"  零点漂移: {pawley['zero_shift']:.4f}°")
            print(f"  Rwp: {pawley['rwp']:.4f}")
            print(f"  GofF: {pawley['goff']:.4f}")
            print(f"  峰数: {pawley['n_peaks']}")