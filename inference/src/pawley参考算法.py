import numpy as np
from lmfit import Parameters, minimize, report_fit
from pymatgen.core import Lattice, Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from scipy.special import voigt_profile

# ====================== 全局常量配置 ======================
WAVELENGTH = 1.54056  # Cu Kα1
TWO_THETA_RANGE = (5, 90)
BG_POLY_ORDER = 3      # 3阶多项式背景
PEAK_NUM_POINTS = 100  # 单峰采样点数

# ====================== 1. 工具函数 ======================
def calc_xrd_pattern(latt_params, sg_num, xrd_wl):
    """
    根据晶格参数+空间群生成全部理论hkl、2θ、多重度
    latt_params: [a,b,c,alpha,beta,gamma]
    return: two_thetas, hkl_list, mults
    """
    a, b, c, alpha, beta, gamma = latt_params
    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    # 虚拟单原子结构，仅用于衍射计算，元素不影响峰位
    struct = Structure(lattice, ["Si"], [[0, 0, 0]])
    xrd_calc = XRDCalculator(wavelength=xrd_wl)
    pat = xrd_calc.get_pattern(struct, two_theta_range=TWO_THETA_RANGE)
    return np.array(pat.two_theta), pat.hkls

def pseudo_voigt(x, center, intensity, U, V, W):
    """Pseudo-Voigt 峰形函数"""
    # FWHM = sqrt(U*tan²θ + V*tanθ + W)
    theta = np.radians(center / 2)
    fwhm = np.sqrt(U * np.tan(theta)**2 + V * np.tan(theta) + W)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gamma = fwhm / 2
    return intensity * voigt_profile(x - center, sigma, gamma)

def poly_background(x, bg_coeffs):
    """多项式背景 y = c0 + c1*x + c2*x² + c3*x³"""
    res = np.zeros_like(x)
    for i, coeff in enumerate(bg_coeffs):
        res += coeff * (x ** i)
    return res

# ====================== 2. Pawley正向模型：输入参数，输出计算谱 ======================
def pawley_calc_spectrum(params, exp_twotheta):
    """
    params: lmfit Parameters对象
    exp_twotheta: 实验全谱2θ坐标
    返回：计算得到的衍射强度谱
    """
    # 1. 读取晶格参数
    a = params["a"].value
    b = params["b"].value
    c = params["c"].value
    alpha = params["alpha"].value
    beta = params["beta"].value
    gamma = params["gamma"].value
    sg_num = params["sg_num"].value
    zero_shift = params["zero_shift"].value  # 仪器零点偏移

    # 2. 峰宽U/V/W
    U = params["U"].value
    V = params["V"].value
    W = params["W"].value

    # 3. 背景系数
    bg_coeffs = [params[f"bg_{i}"].value for i in range(BG_POLY_ORDER + 1)]

    # 4. 生成理论峰位
    theo_2theta_raw, hkl_info = calc_xrd_pattern([a,b,c,alpha,beta,gamma], sg_num, WAVELENGTH)
    # 叠加零点偏移
    theo_2theta = theo_2theta_raw + zero_shift

    # 5. 叠加所有衍射峰
    calc_int = np.zeros_like(exp_twotheta)
    for idx, t0 in enumerate(theo_2theta):
        inten_key = f"int_{idx}"
        peak_int = params[inten_key].value
        calc_int += pseudo_voigt(exp_twotheta, t0, peak_int, U, V, W)

    # 6. 叠加背景
    calc_int += poly_background(exp_twotheta, bg_coeffs)
    return calc_int

# ====================== 3. 最小二乘残差函数 ======================
def pawley_residual(params, exp_twotheta, exp_intensity):
    calc_int = pawley_calc_spectrum(params, exp_twotheta)
    return exp_intensity - calc_int

# ====================== 4. 构建Pawley参数集 ======================
def build_pawley_params(init_latt, sg_num, exp_twotheta):
    """
    init_latt: [a,b,c,alpha,beta,gamma] 初始晶胞（indexing输出，允许2%误差）
    sg_num: 固定空间群编号
    """
    a0, b0, c0, al0, be0, ga0 = init_latt
    params = Parameters()

    # 晶格参数，设置宽松边界适配±2%初始误差
    params.add("a", value=a0, min=a0*0.92, max=a0*1.08, vary=True)
    params.add("b", value=b0, min=b0*0.92, max=b0*1.08, vary=True)
    params.add("c", value=c0, min=c0*0.92, max=c0*1.08, vary=True)
    params.add("alpha", value=al0, min=al0-3, max=al0+3, vary=True)
    params.add("beta", value=be0, min=be0-3, max=be0+3, vary=True)
    params.add("gamma", value=ga0, min=ga0-3, max=ga0+3, vary=True)

    # 固定空间群，不参与优化
    params.add("sg_num", value=sg_num, vary=False)

    # 仪器零点偏移
    params.add("zero_shift", value=0.0, min=-0.3, max=0.3, vary=True)

    # 峰宽U/V/W
    params.add("U", value=0.001, min=0, max=0.02, vary=True)
    params.add("V", value=-0.0005, min=-0.01, max=0.01, vary=True)
    params.add("W", value=0.001, min=0, max=0.01, vary=True)

    # 多项式背景系数
    for i in range(BG_POLY_ORDER + 1):
        params.add(f"bg_{i}", value=10, min=0, max=500, vary=True)

    # 预生成理论峰，为每个hkl分配独立强度参数
    theo_2theta_raw, hkl_info = calc_xrd_pattern(init_latt, sg_num, WAVELENGTH)
    for idx in range(len(theo_2theta_raw)):
        params.add(f"int_{idx}", value=100, min=0, max=2000, vary=True)

    return params

# ====================== 5. 主Pawley拟合入口函数 ======================
def run_pawley_fit(exp_twotheta, exp_int, init_lattice, space_group_num):
    """
    输入：
        exp_twotheta: 实验谱2θ一维数组
        exp_int: 实验衍射强度一维数组
        init_lattice: list [a,b,c,alpha,beta,gamma] indexing初猜晶胞
        space_group_num: int 空间群编号（固定不变）
    返回：lmfit拟合结果对象
    """
    # 构建优化参数
    pars = build_pawley_params(init_lattice, space_group_num, exp_twotheta)
    # 最小二乘拟合
    result = minimize(pawley_residual, pars, args=(exp_twotheta, exp_int), method="leastsq")
    return result

# ====================== 6. 使用示例 ======================
if __name__ == "__main__":
    # 1. 模拟一条实验谱（替换为你读取xy文件的数据）
    exp_2th = np.linspace(10, 80, 2000)
    exp_I = np.random.normal(0, 5, size=exp_2th.shape)

    # 2. Indexing输出初始晶胞（带2%误差示例，真值a=5.4，初值5.292）
    init_cell = [5.292, 5.292, 5.292, 90, 90, 90]
    sg = 225  # 固定空间群Fm-3m

    # 3. 执行Pawley拟合
    fit_result = run_pawley_fit(exp_2th, exp_I, init_cell, sg)

    # 4. 输出拟合报告
    print("===== Pawley拟合完整报告 =====")
    report_fit(fit_result)

    # 5. 提取精修后晶胞
    refined_a = fit_result.params["a"].value
    refined_b = fit_result.params["b"].value
    refined_c = fit_result.params["c"].value
    refined_alpha = fit_result.params["alpha"].value
    refined_beta = fit_result.params["beta"].value
    refined_gamma = fit_result.params["gamma"].value
    print(f"\n精修后晶胞：a={refined_a:.4f}, b={refined_b:.4f}, c={refined_c:.4f}")
    print(f"α={refined_alpha:.2f}, β={refined_beta:.2f}, γ={refined_gamma:.2f}")

    # 6. 计算Rwp（加权残差因子，行业标准评价指标）
    residual = pawley_residual(fit_result.params, exp_2th, exp_I)
    rwp = np.sqrt(np.sum(residual**2) / np.sum(exp_I**2)) * 100
    print(f"Rwp = {rwp:.2f} %")