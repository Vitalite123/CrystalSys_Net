# -*- coding: utf-8 -*-
"""
从 PCOD21/subset10/ 中的 CIF 文件生成理论 XRD 峰值表
使用 Cu Ka1，不包含晶体和仪器误差（均为0）

输出: 2theta, d, (h;k;l), F, rel_I
按 rel_I 降序排列，过滤 rel_I < 1% 的峰

直接使用 Crystal.fromCIF 加载晶体
"""

import os
import sys
import io
import random
import numpy as np
import xrayutilities as xu

xu.config.VERBOSITY = 0

CU_KA1 = 1.54056
TWO_THETA_MAX = 60.0
I_REL_THRESHOLD = 0.01


def load_crystal_via_cif(cif_path):
    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    try:
        cryst = xu.materials.Crystal.fromCIF(cif_path)
    finally:
        sys.stdout = old_stdout
    return cryst


def compute_peaks(cryst, wavelength, tt_max):
    energy = xu.energy(wavelength)

    pd = xu.simpack.PowderDiffraction(
        cryst,
        tt_cutoff=tt_max,
        wl=wavelength
    )

    max_r = max(info["r"] for info in pd.data.values())

    peaks = []
    for hkl, info in pd.data.items():
        twotheta = 2 * info["ang"]

        if twotheta > tt_max:
            continue

        d = cryst.planeDistance(*hkl)
        qvec = cryst.Q(hkl)
        F = cryst.StructureFactor(qvec, en=energy)
        F_abs = abs(F)
        I_rel = info["r"] / max_r if max_r > 0 else 0

        peaks.append({
            "hkl": hkl,
            "twotheta": twotheta,
            "d": d,
            "F": F_abs,
            "I_rel": I_rel,
        })

    peaks.sort(key=lambda p: p["twotheta"])
    return peaks


def write_peak_file(csv_path, peaks):
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("2theta,d,(h;k;l),F,rel_I\n")
        for p in peaks:
            hkl_str = f"({p['hkl'][0]};{p['hkl'][1]};{p['hkl'][2]})"
            f.write(f"{p['twotheta']:.4f},{p['d']:.4f},{hkl_str},{p['F']:.2f},{p['I_rel']:.4f}\n")


def process_cif(cif_path, outdir, tt_max=TWO_THETA_MAX, wavelength=CU_KA1):
    crystal_name = os.path.splitext(os.path.basename(cif_path))[0]

    os.makedirs(outdir, exist_ok=True)

    cryst = load_crystal_via_cif(cif_path)

    peaks = compute_peaks(cryst, wavelength, tt_max)

    filtered = [p for p in peaks if p["I_rel"] >= I_REL_THRESHOLD]
    filtered.sort(key=lambda p: p["I_rel"], reverse=True)

    for p in filtered:
        p["I_rel"] = p["I_rel"] * 100

    csv_path = os.path.join(outdir, f"{crystal_name}_peaks.csv")
    write_peak_file(csv_path, filtered)

    return crystal_name, len(filtered), cryst


if __name__ == "__main__":
    base_dir = r"c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\PCOD21"
    cif_dir = os.path.join(base_dir, "subset10")
    out_dir = os.path.join(base_dir, "PCOD_Peaks")

    cif_files = sorted([f for f in os.listdir(cif_dir) if f.lower().endswith(".cif")])
    total = len(cif_files)
    
    completed_files = set()
    if os.path.exists(out_dir):
        for f in os.listdir(out_dir):
            if f.endswith("_peaks.csv"):
                completed_files.add(f.replace("_peaks.csv", ".cif"))
    
    pending_files = [f for f in cif_files if f not in completed_files]
    skipped_count = len(cif_files) - len(pending_files)
    
    print(f"Found {total} CIF files")
    print(f"Skipping {skipped_count} already processed files")
    print(f"Processing {len(pending_files)} remaining files...\n")

    success_count = 0
    fail_count = 0

    for i, cif_name in enumerate(pending_files, 1):
        cif_path = os.path.join(cif_dir, cif_name)
        print(f"[{i}/{len(pending_files)}] Processing: {cif_name}")

        try:
            name, n_peaks, cryst = process_cif(cif_path, out_dir)
            print(f"  Crystal: {cryst.name}, Peaks: {n_peaks}")
            success_count += 1
        except Exception as e:
            print(f"  Error: {e}")
            fail_count += 1
        print()

    print(f"\n=== Batch Complete ===")
    print(f"Total in subset10: {total}")
    print(f"Skipped (already processed): {skipped_count}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Total peaks files in output: {len(completed_files) + success_count}")
