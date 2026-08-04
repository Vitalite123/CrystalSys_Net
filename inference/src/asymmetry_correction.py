# -*- coding: utf-8 -*-
"""
不对称校正模块
对峰形进行不对称校正
"""

import numpy as np


class AsymmetryCorrection:
    """
    不对称校正类
    实现峰形的不对称校正
    """
    
    def __init__(self):
        self.H = 0.01
        self.L = 0.01
    
    def set_params(self, H=None, L=None):
        """
        设置不对称参数
        
        参数:
            H: 高角度侧不对称参数
            L: 低角度侧不对称参数
        """
        if H is not None:
            self.H = H
        if L is not None:
            self.L = L
    
    def apply_correction(self, peak, two_theta):
        """
        应用不对称校正
        
        参数:
            peak: 峰形值数组
            two_theta: 2θ角度数组（度）
            
        返回:
            校正后的峰形值数组
        """
        if self.H == 0 and self.L == 0:
            return peak
        
        peak_max = np.max(peak)
        if peak_max == 0:
            return peak
        
        idx_max = np.argmax(peak)
        center = two_theta[idx_max]
        
        correction = np.ones_like(peak)
        
        mask_low = two_theta < center
        mask_high = two_theta > center
        
        if self.L != 0:
            delta_low = center - two_theta[mask_low]
            correction[mask_low] = 1 + self.L * delta_low
        
        if self.H != 0:
            delta_high = two_theta[mask_high] - center
            correction[mask_high] = 1 + self.H * delta_high
        
        corrected_peak = peak * correction
        
        corrected_peak = corrected_peak / np.sum(corrected_peak) * np.sum(peak)
        
        return corrected_peak
