"""
方案5: 诊断正交晶系 a/b/c 参数分布
检查 c 收敛慢是否与数据分布有关
"""
import sys
import os
# 从脚本位置定位 Phase_5 目录，将 src 加入搜索路径
script_dir = os.path.dirname(os.path.abspath(__file__))
phase5_dir = os.path.dirname(script_dir)
sys.path.insert(0, phase5_dir)

import numpy as np
from src.dataset import XRDataset
from src.crystal_system_constraint import EG_TO_CRYSTAL_SYSTEM

# 正交晶系 EG 编号
ORTHORHOMBIC_EG_NUMS = [eg for eg in range(1, 102) if EG_TO_CRYSTAL_SYSTEM.get(eg) == 'orthorhombic']

# 加载数据集
dataset_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv'
print(f"Loading dataset from: {dataset_path}")
full_dataset = XRDataset(dataset_path, max_peaks=20)
print(f"Total samples: {len(full_dataset)}")

# 筛选 orthorhombic 样本
orthorhombic_indices = []
for i in range(len(full_dataset)):
    sample = full_dataset[i]
    eg_idx = sample['eg_idx'].item()
    eg_num = eg_idx + 1
    if EG_TO_CRYSTAL_SYSTEM.get(eg_num) == 'orthorhombic':
        orthorhombic_indices.append(i)

print(f"\nOrthorhombic samples found: {len(orthorhombic_indices)}")
print(f"Orthorhombic EG numbers ({len(ORTHORHOMBIC_EG_NUMS)} total): {ORTHORHOMBIC_EG_NUMS}")

# 提取 a, b, c
a_vals, b_vals, c_vals = [], [], []
for idx in orthorhombic_indices:
    sample = full_dataset[idx]
    cell = sample['cell_params']  # (6,) tensor [a, b, c, alpha, beta, gamma]
    a_vals.append(cell[0].item())
    b_vals.append(cell[1].item())
    c_vals.append(cell[2].item())

a_arr = np.array(a_vals)
b_arr = np.array(b_vals)
c_arr = np.array(c_vals)

# ========== 统计输出 ==========
print("\n" + "=" * 70)
print("  正交晶系 a / b / c 参数分布诊断报告")
print("=" * 70)

print(f"\n{'指标':<22} {'a':>14} {'b':>14} {'c':>14}")
print("-" * 66)

metrics = {
    'Count':          (len(a_arr), len(b_arr), len(c_arr)),
    'Mean (Å)':       (a_arr.mean(), b_arr.mean(), c_arr.mean()),
    'Std (Å)':        (a_arr.std(), b_arr.std(), c_arr.std()),
    'Min (Å)':        (a_arr.min(), b_arr.min(), c_arr.min()),
    'Max (Å)':        (a_arr.max(), b_arr.max(), c_arr.max()),
    'Median (Å)':     (np.median(a_arr), np.median(b_arr), np.median(c_arr)),
    'CV (std/mean)':  (a_arr.std()/a_arr.mean(), b_arr.std()/b_arr.mean(), c_arr.std()/c_arr.mean()),
    'IQR (Q3-Q1)':    (np.percentile(a_arr,75)-np.percentile(a_arr,25),
                       np.percentile(b_arr,75)-np.percentile(b_arr,25),
                       np.percentile(c_arr,75)-np.percentile(c_arr,25)),
    'Skewness':       (((a_arr - a_arr.mean())**3).mean() / (a_arr.std()**3 + 1e-8),
                       ((b_arr - b_arr.mean())**3).mean() / (b_arr.std()**3 + 1e-8),
                       ((c_arr - c_arr.mean())**3).mean() / (c_arr.std()**3 + 1e-8)),
}

for label, (va, vb, vc) in metrics.items():
    if label == 'Count':
        print(f"{label:<22} {int(va):>14} {int(vb):>14} {int(vc):>14}")
    else:
        print(f"{label:<22} {va:>14.4f} {vb:>14.4f} {vc:>14.4f}")

# ========== 分箱分布（10个bin）==========
print(f"\n{'分箱直方图 (10 bins)':=^66}")
for name, arr in [('a', a_arr), ('b', b_arr), ('c', c_arr)]:
    counts, edges = np.histogram(arr, bins=10)
    bin_width = edges[1] - edges[0]
    max_count = counts.max()
    print(f"\n{name}: range [{edges[0]:.2f}, {edges[-1]:.2f}], bin_width={bin_width:.2f}")
    for i, cnt in enumerate(counts):
        bar_len = int(cnt / max(max_count, 1) * 40)
        bar = '#' * bar_len
        print(f"  [{edges[i]:>7.2f}, {edges[i+1]:>7.2f}) : {cnt:>5d} {bar}")

# ========== 跨维度比值分析 ==========
print(f"\n{'跨维度比值分析':=^66}")
b_over_a = b_arr / (a_arr + 1e-8)
c_over_a = c_arr / (a_arr + 1e-8)
c_over_b = c_arr / (b_arr + 1e-8)
ratios = {
    'b/a': b_over_a,
    'c/a': c_over_a,
    'c/b': c_over_b,
}
for rname, rval in ratios.items():
    print(f"  {rname}: mean={rval.mean():.4f}, std={rval.std():.4f}, "
          f"range=[{rval.min():.4f}, {rval.max():.4f}]")

# ========== 诊断结论 ==========
print(f"\n{'诊断结论':=^66}")
cv_a, cv_b, cv_c = metrics['CV (std/mean)']
skew_a, skew_b, skew_c = metrics['Skewness']
issues = []

if cv_c > cv_a * 1.5 or cv_c > cv_b * 1.5:
    issues.append(f"[!] c 的变异系数 CV={cv_c:.4f} 显著大于 a({cv_a:.4f})/b({cv_b:.4f})，建议用 log 空间或 Uncertainty Weighting")

if abs(skew_c) > abs(skew_a) * 1.5 or abs(skew_c) > 1.0:
    issues.append(f"[!] c 偏度={skew_c:.4f}（偏态严重），存在长尾分布，建议 log 变换")

if c_arr.max() / (c_arr.min() + 1e-8) > a_arr.max() / (a_arr.min() + 1e-8) * 1.5:
    ratio_range_c = c_arr.max() / (c_arr.min() + 1e-8)
    ratio_range_a = a_arr.max() / (a_arr.min() + 1e-8)
    issues.append(f"[!] c 的值域跨度 {ratio_range_c:.1f}x 显著大于 a 的 {ratio_range_a:.1f}x，建议归一化策略调整")

if c_over_a.std() > 1.0 or c_over_b.std() > 1.0:
    issues.append(f"[!] c/a 或 c/b 比值方差大，说明 c 与 a/b 的关系不稳定，模型难以从 a/b 推断 c")

if not issues:
    issues.append("[OK] a/b/c 分布相对均衡，c 慢可能来自 XRD 数据本身对 c 轴敏感度低，建议尝试方案2(Uncertainty Weighting)或方案4(高LR)")

for issue in issues:
    print(f"  {issue}")

print("\n" + "=" * 70)
