# -*- coding: utf-8 -*-
"""
从 PCOD21/subset10/ 中的 CIF 文件生成带实验误差的粉末 XRD 图谱 (.xyd)
使用 Cu Kα1 和 Cu Kα2 双波长，包含多种实验误差

功能特点：
- 每个CIF文件生成10个具有不同随机误差的XRD图谱
- 支持断点继续（跳过已处理的文件）
- 支持测试模式（随机选择指定数量的CIF文件）
- 支持批量处理所有CIF文件

用法:
  python cif_to_xrd_PCOD21_batch.py --test  # 随机测试2个CIF文件
  python cif_to_xrd_PCOD21_batch.py --test -n 5  # 随机测试5个CIF文件
  python cif_to_xrd_PCOD21_batch.py --batch  # 批量处理所有CIF文件
"""

import os
import sys
import io
import random
import argparse
import numpy as np
import xrayutilities as xu

xu.config.VERBOSITY = 0

TWO_THETA_RANGE = (2.0, 60.0)
STEP = 0.02

CU_KA1 = 1.54056
CU_KA2 = 1.54439
CU_KA_RATIO = 0.66
NUM_SAMPLES_PER_CIF = 10


def pseudo_voigt(x, center, amplitude, sigma, eta=0.5):
    dx = x - center
    gaussian = np.exp(-0.5 * (dx / sigma) ** 2)
    lorentzian = 1 / (1 + (dx / sigma) ** 2)
    return amplitude * (eta * lorentzian + (1 - eta) * gaussian)


def validate_params(params):
    size_lor = params["crystallite_size_lor"] * 1e9
    size_gauss = params["crystallite_size_gauss"] * 1e9
    strain_lor = params["strain_lor"]
    strain_gauss = params["strain_gauss"]
    zero_error = params["zero_error_deg"]
    specimen_disp = params["specimen_displacement"]

    instrument_fwhm = params.get("instrument_fwhm_gauss", 0.1)
    max_total_fwhm = 2.0

    for twotheta in [5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 58.0]:
        theta_rad = np.radians(twotheta / 2)
        cos_theta = np.cos(theta_rad)
        tan_theta = np.tan(theta_rad)

        beta_size_l = 57.3 * 0.9 * 1.5406 / (size_lor * cos_theta) if size_lor > 0 else np.inf
        beta_size_g = 57.3 * 0.9 * 1.5406 / (size_gauss * cos_theta) if size_gauss > 0 else np.inf
        beta_strain_l = 57.3 * 2 * strain_lor * tan_theta
        beta_strain_g = 57.3 * 2 * strain_gauss * tan_theta

        beta_l = np.sqrt(beta_size_l**2 + beta_strain_l**2)
        beta_g = np.sqrt(beta_size_g**2 + beta_strain_g**2)
        beta_total = np.sqrt(beta_l**2 + beta_g**2 + instrument_fwhm**2)

        fwhm = 0.5 * beta_total
        if fwhm > max_total_fwhm:
            return False, f"FWHM too large at {twotheta}deg: {fwhm:.2f} > {max_total_fwhm}deg"

    max_shift = abs(zero_error) + abs(2 * specimen_disp / 0.5)
    if max_shift > 1.0:
        return False, f"Peak shift too large: {max_shift:.2f} > 1.0 deg"

    if instrument_fwhm > 0.5:
        return False, f"Instrument FWHM too large: {instrument_fwhm:.3f} > 0.5"

    return True, "OK"


def randomize_params(max_retries=10):
    for attempt in range(max_retries):
        params = {
            "crystallite_size_lor": np.random.uniform(200e-9, 2000e-9),
            "crystallite_size_gauss": np.random.uniform(200e-9, 2000e-9),
            "strain_lor": np.random.uniform(0.0, 0.005),
            "strain_gauss": np.random.uniform(0.0, 0.005),
            "preferred_orientation_factor": np.random.uniform(0.6, 1.4),
            "zero_error_deg": np.random.uniform(-0.15, 0.15),
            "specimen_displacement": np.random.uniform(-0.0003, 0.0003),
            "I0": 10e3,
            "noise_level": np.random.uniform(0.015, 0.05),
            "instrument_fwhm_gauss": np.random.uniform(0.08, 0.20),
            "background_coeff": [
                0.006,
                -0.2,
                95,
            ],
        }
        is_valid, msg = validate_params(params)
        if is_valid:
            return params

    params["instrument_fwhm_gauss"] = 0.15
    params["strain_lor"] = 0.001
    params["strain_gauss"] = 0.001
    return params


def load_crystal_via_cif(cif_path):
    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    try:
        cryst = xu.materials.Crystal.fromCIF(cif_path)
    finally:
        sys.stdout = old_stdout
    return cryst


def calculate_fwhm_from_params(params, twotheta_deg):
    theta_deg = twotheta_deg / 2
    theta_rad = np.radians(theta_deg)

    size_lor = params["crystallite_size_lor"] * 1e9
    size_gauss = params["crystallite_size_gauss"] * 1e9
    strain_lor = params["strain_lor"]
    strain_gauss = params["strain_gauss"]

    wavelength_A = 1.5406

    beta_size_lor = 57.3 * 0.9 * wavelength_A / (size_lor * np.cos(theta_rad))
    beta_size_gauss = 57.3 * 0.9 * wavelength_A / (size_gauss * np.cos(theta_rad))

    beta_strain_lor = 57.3 * 2 * strain_lor * np.tan(theta_rad)
    beta_strain_gauss = 57.3 * 2 * strain_gauss * np.tan(theta_rad)

    beta_lor = np.sqrt(beta_size_lor**2 + beta_strain_lor**2)
    beta_gauss = np.sqrt(beta_size_gauss**2 + beta_strain_gauss**2)

    instrument_fwhm = params.get("instrument_fwhm_gauss", 0.0)
    beta_total = np.sqrt(beta_lor**2 + beta_gauss**2 + instrument_fwhm**2)

    fwhm = 0.5 * beta_total
    return np.maximum(fwhm, 0.08)


def _simulate_xrd_single_wavelength(cryst, params, wavelength, tt_range, step):
    wl_angstrom = wavelength
    energy = xu.energy(wl_angstrom)

    pd = xu.simpack.PowderDiffraction(cryst, tt_cutoff=tt_range[1], wl=wavelength)

    max_r = max(info["r"] for info in pd.data.values())

    tth = np.arange(tt_range[0], tt_range[1] + step / 2, step)

    background = np.polyval(params["background_coeff"], tth)

    intensity = background.copy()

    for hkl, info in pd.data.items():
        twotheta = 2 * info["ang"]

        if twotheta < tt_range[0] or twotheta > tt_range[1]:
            continue

        qvec = cryst.Q(hkl)
        F = cryst.StructureFactor(qvec, en=energy)
        I_raw = (info["r"] / max_r) * params["I0"]

        twotheta_err = twotheta + params["zero_error_deg"]
        specimen_shift = 2 * np.degrees(params["specimen_displacement"] / 0.5)
        twotheta_shifted = twotheta_err + specimen_shift

        sigma = calculate_fwhm_from_params(params, twotheta_shifted) / 2.355

        peak = pseudo_voigt(tth, twotheta_shifted, I_raw, sigma, eta=0.5)

        intensity += peak

    return tth, intensity


def simulate_xrd(cryst, params, tt_range=TWO_THETA_RANGE, step=STEP):
    tth, intensity_ka1 = _simulate_xrd_single_wavelength(cryst, params, CU_KA1, tt_range, step)
    _, intensity_ka2 = _simulate_xrd_single_wavelength(cryst, params, CU_KA2, tt_range, step)

    intensity = CU_KA_RATIO * intensity_ka1 + (1 - CU_KA_RATIO) * intensity_ka2

    intensity = np.maximum(intensity, 0)

    noise_level = params["noise_level"]
    sigma = noise_level * np.sqrt(np.maximum(intensity, 1e-10))
    intensity = intensity + np.random.normal(0, sigma)
    intensity = np.maximum(intensity, 0)

    return tth, intensity


def write_xyd(path, tth, intensity, params=None):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Simulated powder XRD pattern\n")
        f.write(f"# 2theta range: {tth[0]:.2f} - {tth[-1]:.2f} deg, step: "
                f"{tth[1]-tth[0]:.4f} deg\n")
        if params:
            f.write(f"# I0:                     {params['I0']:.0e}\n")
            f.write(f"# crystallite_size_lor:   {params['crystallite_size_lor']*1e9:.1f} nm\n")
            f.write(f"# crystallite_size_gauss: {params['crystallite_size_gauss']*1e9:.1f} nm\n")
            f.write(f"# strain_lor:             {params['strain_lor']:.4f}\n")
            f.write(f"# strain_gauss:           {params['strain_gauss']:.4f}\n")
            f.write(f"# preferred_orientation_factor: {params['preferred_orientation_factor']:.3f}\n")
            f.write(f"# zero_error_deg:         {params['zero_error_deg']:.4f}\n")
            f.write(f"# specimen_displacement:  {params['specimen_displacement']*1e3:.3f} mm\n")
            f.write(f"# noise_level:            {params['noise_level']:.4f}\n")
            f.write(f"# instrument_fwhm_gauss:  {params['instrument_fwhm_gauss']:.4f}\n")
            f.write(f"# background:             {params['background_coeff']}\n")
        f.write("#\n")
        for t, i in zip(tth, intensity):
            f.write(f"{t:.4f} {i:.6f}\n")


def process_cif(cif_path, outdir, sample_index=0, tt_range=TWO_THETA_RANGE, step=STEP):
    crystal_name = os.path.splitext(os.path.basename(cif_path))[0]

    os.makedirs(outdir, exist_ok=True)

    cryst = load_crystal_via_cif(cif_path)

    params = randomize_params()

    tth, intensity = simulate_xrd(cryst, params, tt_range=tt_range, step=step)

    xyd_path = os.path.join(outdir, f"{crystal_name}_xrd_{sample_index:02d}.xyd")
    write_xyd(xyd_path, tth, intensity, params)

    return crystal_name, len(tth), np.max(intensity), xyd_path


def is_cif_completed(cif_name, outdir):
    """检查某个CIF文件是否已经完成所有10个XRD图谱的生成"""
    crystal_name = os.path.splitext(cif_name)[0]
    for i in range(NUM_SAMPLES_PER_CIF):
        xyd_path = os.path.join(outdir, f"{crystal_name}_xrd_{i:02d}.xyd")
        if not os.path.isfile(xyd_path):
            return False, i  # 返回False和第一个缺失的样本索引
    return True, 0  # 全部完成


def main():
    parser = argparse.ArgumentParser(description="从 PCOD21 CIF 生成带实验误差的粉末 XRD 图谱")
    parser.add_argument("--test", action="store_true", help="测试模式：随机选择CIF文件进行测试")
    parser.add_argument("--batch", action="store_true", help="批处理模式：处理所有CIF文件")
    parser.add_argument("-n", "--num-test", type=int, default=2, help="测试模式下选择的CIF文件数量")
    parser.add_argument("--outdir", default=None, help="输出目录")
    args = parser.parse_args()

    base_dir = r"c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\PCOD21"
    cif_dir = os.path.join(base_dir, "subset10")
    
    if args.outdir:
        out_dir = args.outdir
    else:
        out_dir = os.path.join(base_dir, "PCOD_XRD")

    cif_files = sorted([f for f in os.listdir(cif_dir) if f.lower().endswith(".cif")])
    
    if args.test:
        # 测试模式：随机选择指定数量的CIF文件
        num_test = min(args.num_test, len(cif_files))
        sample_files = random.sample(cif_files, num_test)
        print(f"=== 测试模式 ===")
        print(f"随机选择了 {len(sample_files)} 个CIF文件进行测试")
        print(f"每个CIF文件将生成 {NUM_SAMPLES_PER_CIF} 个XRD图谱\n")

        success_count = 0
        fail_count = 0

        for cif_name in sample_files:
            print(f"Processing: {cif_name}")
            cif_path = os.path.join(cif_dir, cif_name)
            
            try:
                completed, start_idx = is_cif_completed(cif_name, out_dir)
                if completed:
                    print(f"  已完成，跳过")
                    success_count += 1
                    print()
                    continue
                
                for i in range(start_idx, NUM_SAMPLES_PER_CIF):
                    name, n_points, max_i, xyd_path = process_cif(cif_path, out_dir, sample_index=i)
                    print(f"  Sample {i+1:2d}: Points: {n_points}, Max I: {max_i:.2f}")
                
                print(f"  Output directory: {out_dir}\n")
                success_count += 1
            except Exception as e:
                print(f"  Error: {e}\n")
                fail_count += 1

        print(f"=== 测试完成 ===")
        print(f"成功: {success_count}, 失败: {fail_count}")

    elif args.batch:
        # 批处理模式：处理所有CIF文件
        print(f"=== 批处理模式 ===")
        total_cifs = len(cif_files)
        print(f"发现 {total_cifs} 个CIF文件")
        
        # 检查已完成的文件
        completed_cifs = []
        pending_cifs = []
        for cif_name in cif_files:
            completed, _ = is_cif_completed(cif_name, out_dir)
            if completed:
                completed_cifs.append(cif_name)
            else:
                pending_cifs.append(cif_name)
        
        print(f"已完成: {len(completed_cifs)} 个CIF文件")
        print(f"待处理: {len(pending_cifs)} 个CIF文件\n")

        success_count = 0
        fail_count = 0

        for i, cif_name in enumerate(pending_cifs, 1):
            print(f"[{i}/{len(pending_cifs)}] Processing: {cif_name}")
            cif_path = os.path.join(cif_dir, cif_name)
            
            try:
                _, start_idx = is_cif_completed(cif_name, out_dir)
                
                for j in range(start_idx, NUM_SAMPLES_PER_CIF):
                    name, n_points, max_i, xyd_path = process_cif(cif_path, out_dir, sample_index=j)
                    print(f"  Sample {j+1:2d}: Points: {n_points}, Max I: {max_i:.2f}")
                
                success_count += 1
            except Exception as e:
                print(f"  Error: {e}")
                fail_count += 1
            print()

        print(f"=== 批处理完成 ===")
        print(f"总CIF文件数: {total_cifs}")
        print(f"已跳过（已完成）: {len(completed_cifs)}")
        print(f"本次成功处理: {success_count}")
        print(f"本次处理失败: {fail_count}")
        print(f"总已处理: {len(completed_cifs) + success_count}")

    else:
        parser.print_help()
        print("\n使用示例:")
        print("  python cif_to_xrd_PCOD21_batch.py --test          # 随机测试2个CIF文件")
        print("  python cif_to_xrd_PCOD21_batch.py --test -n 5    # 随机测试5个CIF文件")
        print("  python cif_to_xrd_PCOD21_batch.py --batch        # 批处理所有CIF文件")


if __name__ == "__main__":
    main()
