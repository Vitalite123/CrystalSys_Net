# -*- coding: utf-8 -*-
"""
Pawley全谱拟合器
功能：同时优化晶胞参数和强度的全谱拟合
与Le Bail的区别：Pawley方法同时优化晶胞参数和强度，而Le Bail只优化强度
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from scipy.optimize import minimize

from .enhanced_hkl_generator import EnhancedHKLGenerator, WAVELENGTH
from .peak_profile import PeakProfile
from .asymmetry_correction import AsymmetryCorrection
from .r_factors import RFactorCalculator
from .background import BackgroundFitter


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
        
        # 拟合参数
        self.intensities = None
        self.hkl_list = None
        self.optimized_cell_params = None
        self.optimized_zero_shift = 0.0
        self.calculated_pattern = None
        self.residual = None
        
    def fit(self, 
            two_theta: np.ndarray,
            intensity: np.ndarray,
            space_group: int,
            initial_cell_params: Dict,
            max_hkl: int = 10,
            max_iterations: int = 1000,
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
            max_iterations: 最大迭代次数（默认1000）
            optimize_profile_params: 是否优化峰形参数
            profile_optimization_freq: 峰形参数优化频率（默认50，降低优化频率）
            cell_param_optimization_freq: 晶胞参数优化频率（默认100）
            
        返回:
            Dict: 拟合结果
        """
        print("=" * 80)
        print("Pawley全谱拟合")
        print("=" * 80)
        
        # 步骤1: 计算背景
        print("\n步骤1: 计算背景...")
        background = self.bg_fitter.fit_background(two_theta, intensity)
        print(f"  ✓ 背景计算完成")
        
        # 步骤2: 使用初始晶胞参数生成HKL列表
        print("\n步骤2: 生成HKL反射列表...")
        two_theta_range = (float(np.min(two_theta)), float(np.max(two_theta)))
        self.hkl_list = self.hkl_generator.generate_hkl_list(
            space_group, initial_cell_params, two_theta_range, max_hkl
        )
        print(f"  ✓ 生成 {len(self.hkl_list)} 个HKL反射")
        
        # 步骤3: 初始化峰形参数（使用更合理的初始值）
        print("\n步骤3: 初始化峰形参数...")
        self._initialize_profile_params()
        print(f"  ✓ 峰形参数初始化完成: U={self.peak_profile.U:.4f}, V={self.peak_profile.V:.4f}, W={self.peak_profile.W:.4f}, eta={self.peak_profile.eta:.4f}, H={self.asymmetry.H:.4f}, L={self.asymmetry.L:.4f}")
        
        # 步骤4: 初始化强度（从观测数据中读取峰高）
        print("\n步骤4: 初始化峰强度...")
        self.intensities = self._initialize_intensities(two_theta, intensity - background, self.hkl_list)
        print(f"  ✓ 初始化 {len(self.intensities)} 个峰强度")
        print(f"  ✓ 强度范围: {np.min(self.intensities):.4f} - {np.max(self.intensities):.4f}")
        
        # 步骤5: Pawley全谱拟合（同时优化晶胞参数和强度）
        print(f"\n步骤5: Pawley全谱拟合（{max_iterations}次迭代）...")
        self.optimized_cell_params = initial_cell_params.copy()
        self.optimized_zero_shift = 0.0
        iterations = self._perform_pawley_fitting(
            two_theta, intensity, background, space_group,
            max_iterations, max_hkl, two_theta_range,
            optimize_profile_params, profile_optimization_freq,
            cell_param_optimization_freq
        )
        
        # 步骤6: 计算最终R因子
        print("\n步骤6: 计算R因子...")
        r_factors = self.r_factor_calc.calculate(intensity - background, self.calculated_pattern)
        
        # 返回完整结果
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
        """初始化峰形参数 - 使用更合理的初始值"""
        # 使用更小的初始值，避免峰宽过大
        self.peak_profile.U = 0.005
        self.peak_profile.V = 0.01
        self.peak_profile.W = 0.005
        self.peak_profile.eta = 0.3  # 偏向高斯函数
        # 初始化不对称参数
        self.asymmetry.H = 0.01
        self.asymmetry.L = 0.01
    
    def _initialize_intensities(self, two_theta: np.ndarray, intensity: np.ndarray,
                               hkl_list: List[Tuple]) -> np.ndarray:
        """
        初始化峰强度 - 从观测数据中读取峰高
        
        参数:
            two_theta: 2θ角度数组
            intensity: 强度数组
            hkl_list: HKL列表

        返回:
            初始强度数组
        """
        intensities = np.zeros(len(hkl_list))

        for i, (h, k, l, d, two_theta_theoretical) in enumerate(hkl_list):
            # 找到理论峰位置附近的观测强度
            idx = np.argmin(np.abs(two_theta - two_theta_theoretical))
            window = 3  # 使用较小的窗口（3个点），减少重叠影响
            start = max(0, idx - window)
            end = min(len(intensity), idx + window + 1)
            
            # 使用中位数而不是最大值，减少异常值影响
            if end > start:
                # 计算背景（窗口两端的最小值）
                bg_level = min(intensity[start], intensity[end-1])
                # 峰高 = 中位数 - 背景
                peak_height = np.median(intensity[start:end]) - bg_level
                intensities[i] = max(0, peak_height)
            else:
                intensities[i] = 0

        # 归一化强度，使得计算谱的总强度与观测谱的总强度匹配
        # 先将intensities赋值给self.intensities，以便_calculate_pattern能够使用
        self.intensities = intensities
        
        # 计算初始谱
        self.peak_profile.set_params(self.peak_profile.U, self.peak_profile.V, 
                                    self.peak_profile.W, self.peak_profile.eta)
        
        calculated_pattern = self._calculate_pattern(two_theta)

        # 计算缩放因子
        observed_sum = np.sum(intensity)
        calculated_sum = np.sum(calculated_pattern)

        if calculated_sum > 0:
            scale_factor = observed_sum / calculated_sum
            self.intensities *= scale_factor
            intensities = self.intensities.copy()

        # 注释掉95分位数截断，保留完整的强度分布
        # max_intensity = np.percentile(intensities, 95)
        # intensities = np.minimum(intensities, max_intensity)
        # self.intensities = intensities.copy()

        return intensities
    
    def _perform_pawley_fitting(self,
                                two_theta: np.ndarray,
                                intensity: np.ndarray,
                                background: np.ndarray,
                                space_group: int,
                                max_iterations: int,
                                max_hkl: int,
                                two_theta_range: Tuple[float, float],
                                optimize_profile_params: bool,
                                profile_optimization_freq: int,
                                cell_param_optimization_freq: int) -> int:
        """
        执行Pawley拟合（同时优化晶胞参数和强度）
        
        返回:
            int: 实际迭代次数
        """
        # 计算初始谱
        self.calculated_pattern = self._calculate_pattern(two_theta)
        prev_intensities = self.intensities.copy()
        
        for iteration in range(max_iterations):
            # 计算残差
            residual = intensity - background - self.calculated_pattern
            
            # 更新强度（使用Le Bail方法的强度更新）
            self._update_intensities(two_theta, residual, iteration)
            
            # 重新计算谱
            self.calculated_pattern = self._calculate_pattern(two_theta)
            
            # 优化晶胞参数（每隔N次迭代）
            if (iteration + 1) % cell_param_optimization_freq == 0:
                self._optimize_cell_parameters(
                    two_theta, intensity, background, 
                    space_group, max_hkl, two_theta_range
                )
                # 重新计算谱
                self.calculated_pattern = self._calculate_pattern(two_theta)
            
            # 优化峰形参数
            if optimize_profile_params and (iteration + 1) % profile_optimization_freq == 0:
                self._update_profile_params(two_theta, intensity, background, self.calculated_pattern)
                # 重新计算谱
                self.calculated_pattern = self._calculate_pattern(two_theta)

            # 添加温和的缩放因子调整（每10次迭代）
            if (iteration + 1) % 10 == 0:
                observed_total = np.sum(intensity - background)
                calculated_total = np.sum(self.calculated_pattern)
                if calculated_total > 0:
                    scale_factor = observed_total / calculated_total
                    # 温和地调整（只调整20%的差异）
                    adjustment = 1.0 + 0.2 * (scale_factor - 1.0)
                    self.intensities *= adjustment

            # 打印进度
            if (iteration + 1) % 100 == 0 or (iteration + 1) == max_iterations:
                r_factors = self.r_factor_calc.calculate(intensity - background, self.calculated_pattern)
                rwp = r_factors['Rwp']
                max_int = np.max(self.intensities)
                mean_int = np.mean(self.intensities)
                obs_max = np.max(intensity - background)
                obs_mean = np.mean(intensity - background)
                print(f"  迭代 {iteration + 1}/{max_iterations}: Rwp={rwp:.2f}%, 最大峰={max_int:.2f}(观测:{obs_max:.2f}), 平均峰={mean_int:.4f}(观测:{obs_mean:.4f})")            # 收敛检测（强度变化）
            intensity_change = np.mean(np.abs(self.intensities - prev_intensities))
            if iteration > 200 and intensity_change < 0.0005:
                print(f"  收敛：强度变化 < 0.0005，提前停止迭代")
                break
            
            # 保存当前强度
            prev_intensities = self.intensities.copy()
        
        # 计算最终残差
        self.residual = intensity - background - self.calculated_pattern
        
        return iteration + 1
    
    def _update_intensities(self, two_theta: np.ndarray, residual: np.ndarray, iteration: int):
        """
        更新强度（使用Le Bail方法的强度更新算法）
        
        参数:
            two_theta: 2θ角度数组
            residual: 残差数组
            iteration: 当前迭代次数
        """
        # 安全检查：确保HKL列表和强度数组长度一致
        if len(self.hkl_list) != len(self.intensities):
            print(f"  警告：HKL列表长度({len(self.hkl_list)})与强度数组长度({len(self.intensities)})不一致，重新初始化强度")
            # 重新初始化强度
            self.intensities = self._initialize_intensities(two_theta, residual + self.calculated_pattern, self.hkl_list)
            return
        
        # 自适应阻尼因子（更细致的分阶段策略）
        if iteration < 100:
            damping_factor = 0.15  # 早期：较大的步幅
        elif iteration < 300:
            damping_factor = 0.10  # 中期：中等步幅
        elif iteration < 600:
            damping_factor = 0.06  # 后期：较小步幅
        else:
            damping_factor = 0.03  # 收敛期：极小步幅
        
        # 保存旧强度
        old_intensities = self.intensities.copy()
        
        # 矩阵化计算峰形
        peak_matrix = np.zeros((len(two_theta), len(self.hkl_list)))
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
            x0 = two_theta_theoretical + self.optimized_zero_shift
            peak_matrix[:, i] = self.peak_profile.pseudo_voigt(two_theta, x0, 1.0)
            # 应用不对称校正
            peak_matrix[:, i] = self.asymmetry.apply_correction(peak_matrix[:, i], two_theta)
        
        # 计算强度调整（矩阵运算）
        numerator = np.sum(residual[:, np.newaxis] * peak_matrix, axis=0)
        denominator = np.sum(peak_matrix ** 2, axis=0)
        
        valid_mask = denominator > 1e-10
        delta_I = np.zeros_like(self.intensities)
        delta_I[valid_mask] = numerator[valid_mask] / denominator[valid_mask]
        
        # 更新强度
        self.intensities += damping_factor * delta_I
        
        # 确保强度为正
        self.intensities = np.maximum(self.intensities, 0.0)
        
        # 注释掉95分位数截断，避免限制峰高
        # if len(self.intensities) > 0:
        #     max_intensity = np.percentile(self.intensities, 95)
        #     self.intensities = np.minimum(self.intensities, max_intensity)
        
        # 注释掉归一化约束，避免峰高被持续稀释
        # if np.sum(self.intensities) > 0:
        #     self.intensities = self.intensities / np.sum(self.intensities)
    
    def _optimize_cell_parameters(self,
                                  two_theta: np.ndarray,
                                  intensity: np.ndarray,
                                  background: np.ndarray,
                                  space_group: int,
                                  max_hkl: int,
                                  two_theta_range: Tuple[float, float]):
        """
        优化晶胞参数
        
        参数:
            two_theta: 2θ角度数组
            intensity: 强度数组
            background: 背景
            space_group: 空间群编号
            max_hkl: 最大HKL指数
            two_theta_range: 2θ范围
        """
        # 定义目标函数
        def objective(params):
            # params: [a, b, c, alpha, beta, gamma, zero_shift]
            a, b, c, alpha, beta, gamma, zero_shift = params
            
            # 构建临时晶胞参数
            temp_cell_params = {
                'a': a,
                'b': b,
                'c': c,
                'alpha': alpha,
                'beta': beta,
                'gamma': gamma
            }
            
            # 生成HKL列表
            temp_hkl_list = self.hkl_generator.generate_hkl_list(
                space_group, temp_cell_params, two_theta_range, max_hkl
            )
            
            # 计算谱（使用临时HKL列表，但强度使用前N个或插值）
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(temp_hkl_list):
                x0 = two_theta_theoretical + zero_shift
                # 使用当前强度（如果超出范围，使用最后一个强度）
                intensity_val = self.intensities[i] if i < len(self.intensities) else self.intensities[-1]
                peak = self.peak_profile.pseudo_voigt(two_theta, x0, intensity_val)
                # 应用不对称校正
                peak = self.asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            # 计算Rwp
            residual = intensity - background - temp_pattern
            rwp = np.sqrt(np.sum(residual**2) / np.sum((intensity - background)**2))
            
            return rwp
        
        # 初始参数
        initial_params = [
            self.optimized_cell_params['a'],
            self.optimized_cell_params['b'],
            self.optimized_cell_params['c'],
            self.optimized_cell_params['alpha'],
            self.optimized_cell_params['beta'],
            self.optimized_cell_params['gamma'],
            self.optimized_zero_shift
        ]
        
        # 边界约束
        bounds = [
            (0.1, 100.0),   # a
            (0.1, 100.0),   # b
            (0.1, 100.0),   # c
            (30.0, 180.0),  # alpha
            (30.0, 180.0),  # beta
            (30.0, 180.0),  # gamma
            (-0.1, 0.1)     # zero_shift
        ]
        
        # 优化
        result = minimize(
            objective,
            initial_params,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 100}
        )
        
        if result.success:
            a, b, c, alpha, beta, gamma, zero_shift = result.x
            
            # 根据空间群检查并应用晶系对称性约束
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
            
            # 重新生成HKL列表
            self.hkl_list = self.hkl_generator.generate_hkl_list(
                space_group, self.optimized_cell_params, two_theta_range, max_hkl
            )
            
            # 重新初始化强度（因为HKL列表可能改变了）
            # 保存当前强度比例
            current_intensity_ratio = self.intensities / np.sum(self.intensities) if np.sum(self.intensities) > 0 else None
            
            # 重新从观测数据中读取峰高
            self.intensities = self._initialize_intensities(two_theta, intensity - background, self.hkl_list)
            
            # 如果有旧的强度比例，尝试保留
            if current_intensity_ratio is not None and len(self.intensities) == len(current_intensity_ratio):
                # 混合新的和旧的强度
                self.intensities = 0.5 * self.intensities + 0.5 * current_intensity_ratio * np.sum(self.intensities)
            
            print(f"    ✓ 晶胞参数优化: a={a:.5f}, b={b:.5f}, c={c:.5f}, " +
                  f"α={alpha:.2f}°, β={beta:.2f}°, γ={gamma:.2f}°, zero_shift={zero_shift:.4f}°, HKL数量={len(self.hkl_list)}")
            print(f"    ✓ 晶系对称性约束已应用: {crystal_system}")
    
    def _update_profile_params(self, two_theta: np.ndarray, intensity: np.ndarray, 
                              background: np.ndarray, calculated_pattern: np.ndarray):
        """
        优化峰形参数 - 使用保守的优化策略
        
        参数:
            two_theta: 2θ角度数组
            intensity: 强度数组
            background: 背景
            calculated_pattern: 计算谱
        """
        # 步骤1：只优化UVW（保持eta不变）
        def objective_uvw(x):
            U, V, W = x
            # 临时设置峰形参数
            temp_profile = PeakProfile()
            temp_profile.set_params(U, V, W, self.peak_profile.eta)
            
            # 计算谱（应用不对称校正）
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = temp_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                # 应用不对称校正
                peak = self.asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            # 计算Rwp
            residual = intensity - background - temp_pattern
            rwp = np.sqrt(np.sum(residual**2) / np.sum((intensity - background)**2))
            
            return rwp
        
        # UVW的初始猜测和边界（更保守的边界）
        x0_uvw = [self.peak_profile.U, self.peak_profile.V, self.peak_profile.W]
        bounds_uvw = [
            (0.001, 0.1),  # U (降低上限到0.1)
            (0.001, 0.1),  # V
            (0.001, 0.1)   # W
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
        
        # 步骤2：只优化eta（保持UVW不变）
        def objective_eta(x):
            eta = x[0]
            # 临时设置峰形参数
            temp_profile = PeakProfile()
            temp_profile.set_params(self.peak_profile.U, self.peak_profile.V, 
                                 self.peak_profile.W, eta)
            
            # 计算谱（应用不对称校正）
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = temp_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                # 应用不对称校正
                peak = self.asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            # 计算Rwp
            residual = intensity - background - temp_pattern
            rwp = np.sqrt(np.sum(residual**2) / np.sum((intensity - background)**2))
            
            return rwp
        
        # eta的初始猜测和边界（限制范围，防止趋向纯洛伦兹）
        x0_eta = [self.peak_profile.eta]
        bounds_eta = [(0.1, 0.7)]  # eta限制在0.1-0.7之间，避免过高
        
        try:
            result_eta = minimize(objective_eta, x0_eta, bounds=bounds_eta, 
                                 method='L-BFGS-B', options={'maxiter': 20, 'ftol': 1e-6})
            if result_eta.success:
                self.peak_profile.eta = result_eta.x[0]
                print(f"    ✓ eta优化完成: eta={self.peak_profile.eta:.4f}")
        except:
            print(f"    eta优化失败，保持原值")
        
        # 步骤3：只优化H（保持UVW和eta不变）
        def objective_H(x):
            H = x[0]
            # 临时设置不对称参数
            temp_asymmetry = AsymmetryCorrection()
            temp_asymmetry.set_params(H=H, L=self.asymmetry.L)
            
            # 计算谱（应用不对称校正）
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = self.peak_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                # 应用不对称校正
                peak = temp_asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            # 计算Rwp
            residual = intensity - background - temp_pattern
            rwp = np.sqrt(np.sum(residual**2) / np.sum((intensity - background)**2))
            
            return rwp
        
        # H的初始猜测和边界
        x0_H = [self.asymmetry.H]
        bounds_H = [(0.0, 0.1)]  # H限制在0.0-0.1之间
        
        try:
            result_H = minimize(objective_H, x0_H, bounds=bounds_H, 
                               method='L-BFGS-B', options={'maxiter': 20, 'ftol': 1e-6})
            if result_H.success:
                self.asymmetry.H = result_H.x[0]
                print(f"    ✓ H优化完成: H={self.asymmetry.H:.4f}")
        except:
            print(f"    H优化失败，保持原值")
        
        # 步骤4：只优化L（保持UVW、eta和H不变）
        def objective_L(x):
            L = x[0]
            # 临时设置不对称参数
            temp_asymmetry = AsymmetryCorrection()
            temp_asymmetry.set_params(H=self.asymmetry.H, L=L)
            
            # 计算谱（应用不对称校正）
            temp_pattern = np.zeros_like(two_theta)
            for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
                x0 = two_theta_theoretical + self.optimized_zero_shift
                peak = self.peak_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
                # 应用不对称校正
                peak = temp_asymmetry.apply_correction(peak, two_theta)
                temp_pattern += peak
            
            # 计算Rwp
            residual = intensity - background - temp_pattern
            rwp = np.sqrt(np.sum(residual**2) / np.sum((intensity - background)**2))
            
            return rwp
        
        # L的初始猜测和边界
        x0_L = [self.asymmetry.L]
        bounds_L = [(0.0, 0.1)]  # L限制在0.0-0.1之间
        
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
        """
        根据空间群编号检测晶系
        
        参数:
            space_group: 空间群编号（1-230）
            
        返回:
            str: 晶系名称
        """
        # 空间群编号范围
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
                                  crystal_system: str, space_group: int) -> Tuple[float, float, float, float, float, float]:
        """
        根据晶系对称性约束晶胞参数
        
        参数:
            a, b, c: 晶胞边长
            alpha, beta, gamma: 晶胞角度
            crystal_system: 晶系名称
            space_group: 空间群编号
            
        返回:
            (a, b, c, alpha, beta, gamma): 约束后的参数
        """
        # 将角度转换为弧度进行比较
        alpha_rad = np.radians(alpha)
        beta_rad = np.radians(beta)
        gamma_rad = np.radians(gamma)
        
        if crystal_system == 'cubic':
            # 立方晶系：a = b = c, α = β = γ = 90°
            a = b = c = (a + b + c) / 3  # 取平均值
            alpha = beta = gamma = 90.0
            print(f"      立方晶系约束: a=b=c={a:.5f}, α=β=γ=90.0°")
            
        elif crystal_system == 'tetragonal':
            # 四方晶系：a = b ≠ c, α = β = γ = 90°
            a = b = (a + b) / 2
            alpha = beta = gamma = 90.0
            print(f"      四方晶系约束: a=b={a:.5f}, c={c:.5f}, α=β=γ=90.0°")
            
        elif crystal_system == 'hexagonal':
            # 六方晶系：a = b ≠ c, α = β = 90°, γ = 120°
            a = b = (a + b) / 2
            alpha = beta = 90.0
            gamma = 120.0
            print(f"      六方晶系约束: a=b={a:.5f}, c={c:.5f}, α=β=90.0°, γ=120.0°")
            
        elif crystal_system == 'trigonal':
            # 三方晶系：可以是三方晶系或菱面体
            if space_group in [146, 148, 155, 160, 161, 166, 167]:
                # 菱面体（R格子）：a = b = c, α = β = γ
                a = b = c = (a + b + c) / 3
                alpha = beta = gamma = (alpha + beta + gamma) / 3
                print(f"      三方晶系（菱面体）约束: a=b=c={a:.5f}, α=β=γ={alpha:.2f}°")
            else:
                # 三方晶系（P格子）：a = b ≠ c, α = β = 90°, γ = 120°
                a = b = (a + b) / 2
                alpha = beta = 90.0
                gamma = 120.0
                print(f"      三方晶系（三方）约束: a=b={a:.5f}, c={c:.5f}, α=β=90.0°, γ=120.0°")
            
        elif crystal_system == 'orthorhombic':
            # 正交晶系：a ≠ b ≠ c, α = β = γ = 90°
            alpha = beta = gamma = 90.0
            print(f"      正交晶系约束: a={a:.5f}, b={b:.5f}, c={c:.5f}, α=β=γ=90.0°")
            
        elif crystal_system == 'monoclinic':
            # 单斜晶系：a ≠ b ≠ c, α = γ = 90°, β > 90°（b轴为唯一轴）
            alpha = 90.0
            gamma = 90.0
            # 确保β > 90°
            if beta <= 90.0:
                beta = 90.1
            print(f"      单斜晶系约束: a={a:.5f}, b={b:.5f}, c={c:.5f}, α=γ=90.0°, β={beta:.2f}°（b轴为唯一轴）")
            
        elif crystal_system == 'triclinic':
            # 三斜晶系：a ≠ b ≠ c, α ≠ β ≠ γ ≠ 90°
            # 无对称性约束
            print(f"      三斜晶系: 无对称性约束")
        
        else:
            print(f"      未知晶系，不应用约束")
        
        return a, b, c, alpha, beta, gamma
    
    def _calculate_pattern(self, two_theta: np.ndarray) -> np.ndarray:
        """
        计算理论谱（应用不对称校正）
        
        参数:
            two_theta: 2θ角度数组
            
        返回:
            计算谱
        """
        pattern = np.zeros_like(two_theta)
        
        # 安全检查：确保HKL列表和强度数组长度一致
        if self.intensities is None or len(self.hkl_list) != len(self.intensities):
            print(f"  警告：HKL列表长度({len(self.hkl_list)})与强度数组长度({len(self.intensities) if self.intensities is not None else 'None'})不一致")
            return pattern
        
        for i, (h, k, l, d, two_theta_theoretical) in enumerate(self.hkl_list):
            x0 = two_theta_theoretical + self.optimized_zero_shift
            peak = self.peak_profile.pseudo_voigt(two_theta, x0, self.intensities[i])
            # 应用不对称校正
            peak = self.asymmetry.apply_correction(peak, two_theta)
            pattern += peak
        
        return pattern
    
    def save_results(self, output_dir: Path):
        """
        保存拟合结果
        
        参数:
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存HKL列表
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
        
        # 保存拟合摘要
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
