# -*- coding: utf-8 -*-
"""
EG-SG-晶系 映射模块。

数据来源（4 个 Reference CSV）：
    Reference/EG_SG_mapping.csv              - EG→SG列表（核心）
    Reference/消光组-空间群编号.csv            - EG→SG编号（备用，与 EG_SG_mapping 等价）
    Reference/空间群编号与名称映射表.csv        - SG编号→SG符号
    Reference/晶系-EG-SG分组表.csv             - 晶系→EG/SG 分组（提供 EG↔晶系交叉验证）

Phase_5/src/crystal_system_constraint.py 已内置 EG_TO_CRYSTAL_SYSTEM 映射（1-101），
本模块以 Reference CSV 为权威来源，提供：
    - EG_TO_SG_NUMS:    {eg_num: [sg_num, ...]}
    - SG_NUM_TO_NAME:   {sg_num: 'P1', ...}
    - EG_TO_SG_NAMES:   {eg_num: ['P1', 'P-1', ...]}
    - EG_TO_CRYSTAL_SYSTEM: {eg_num: 'triclinic', ...}（与 Phase_5 一致，但由 CSV 交叉验证）
    - CRYSTAL_SYSTEM_TO_EGS: {'cubic': [85,...,101], ...}
"""
import os
import csv
import ast
from typing import Dict, List

# 晶系名称中英文映射
CS_CN_TO_EN = {
    '三斜晶系': 'triclinic',
    '单斜晶系': 'monoclinic',
    '正交晶系': 'orthorhombic',
    '四方晶系': 'tetragonal',
    '三方晶系': 'trigonal',
    '六方晶系': 'hexagonal',
    '立方晶系': 'cubic',
}


def _parse_int_list(s: str) -> List[int]:
    """解析 "1, 2, 3" 或 "1,2,3" 为 [1, 2, 3]"""
    s = s.strip().strip('"').strip("'")
    if not s:
        return []
    parts = [p.strip() for p in s.split(',')]
    return [int(p) for p in parts if p]


def _parse_str_list(s: str) -> List[str]:
    """解析 "P1, P-1" 为 ['P1', 'P-1']"""
    s = s.strip().strip('"').strip("'")
    if not s:
        return []
    return [p.strip() for p in s.split(',') if p.strip()]


def _parse_eg_list(s: str) -> List[int]:
    """解析 "EG1,EG2,EG3" 为 [1, 2, 3]"""
    s = s.strip().strip('"').strip("'")
    if not s:
        return []
    parts = [p.strip() for p in s.split(',') if p.strip()]
    nums = []
    for p in parts:
        if p.upper().startswith('EG'):
            try:
                nums.append(int(p[2:]))
            except ValueError:
                continue
        else:
            try:
                nums.append(int(p))
            except ValueError:
                continue
    return nums


def load_mappings(reference_dir: str) -> Dict:
    """
    从 Reference/ 加载所有映射表。

    Args:
        reference_dir: str - Reference/ 目录的绝对路径

    Returns:
        dict 含 5 个键：
            'EG_TO_SG_NUMS':    {eg_num: [sg_num, ...]}
            'SG_NUM_TO_NAME':   {sg_num: 'P1', ...}
            'EG_TO_SG_NAMES':   {eg_num: ['P1', 'P-1', ...]}
            'EG_TO_CRYSTAL_SYSTEM': {eg_num: 'triclinic', ...}
            'CRYSTAL_SYSTEM_TO_EGS': {'cubic': [85,...,101], ...}
    """
    # 1. 加载 EG→SG 编号列表（核心来源：EG_SG_mapping.csv）
    # 注：CSV 文件带 BOM，必须用 utf-8-sig 解码，否则首列名变为 '\ufeffEG'
    eg_sg_path = os.path.join(reference_dir, 'EG_SG_mapping.csv')
    eg_to_sg_nums = {}
    eg_to_sg_names = {}

    if os.path.exists(eg_sg_path):
        with open(eg_sg_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 列：EG, Space_Groups, SG Name
                eg_str = row.get('EG', '').strip()
                if not eg_str.upper().startswith('EG'):
                    continue
                try:
                    eg_num = int(eg_str[2:])
                except ValueError:
                    continue
                eg_to_sg_nums[eg_num] = _parse_int_list(row.get('Space_Groups', ''))
                eg_to_sg_names[eg_num] = _parse_str_list(row.get('SG Name', ''))
    else:
        # 备用：从 消光组-空间群编号.csv 加载
        backup_path = os.path.join(reference_dir, '消光组-空间群编号.csv')
        with open(backup_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                eg_str = row.get('消光组', '').strip()
                if not eg_str.upper().startswith('EG'):
                    continue
                try:
                    eg_num = int(eg_str[2:])
                except ValueError:
                    continue
                eg_to_sg_nums[eg_num] = _parse_int_list(row.get('空间群编号', ''))
        # SG 名字暂留空，后续从 SG_NUM_TO_NAME 补全
        eg_to_sg_names = {eg: [] for eg in eg_to_sg_nums}

    # 2. 加载 SG 编号→名称（空间群编号与名称映射表.csv）
    sg_name_path = os.path.join(reference_dir, '空间群编号与名称映射表.csv')
    sg_num_to_name = {}
    if os.path.exists(sg_name_path):
        with open(sg_name_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    sg_num = int(row.get('空间群编号', '').strip())
                    sg_name = row.get('空间群符号(HM)', '').strip()
                    sg_num_to_name[sg_num] = sg_name
                except (ValueError, KeyError):
                    continue

    # 补全 EG_TO_SG_NAMES（若核心 CSV 未提供 SG Name）
    for eg_num, sg_nums in eg_to_sg_nums.items():
        if not eg_to_sg_names.get(eg_num):
            eg_to_sg_names[eg_num] = [sg_num_to_name.get(sg, '') for sg in sg_nums]

    # 3. 加载晶系-EG-SG 分组表（晶系-EG-SG分组表.csv）
    cs_path = os.path.join(reference_dir, '晶系-EG-SG分组表.csv')
    eg_to_crystal_system = {}
    crystal_system_to_egs = {cs: [] for cs in CS_CN_TO_EN.values()}

    if os.path.exists(cs_path):
        with open(cs_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                cs_cn = row.get('晶系名称', '').strip()
                cs_en = CS_CN_TO_EN.get(cs_cn)
                if cs_en is None:
                    continue
                eg_list = _parse_eg_list(row.get('所包含EG', ''))
                for eg_num in eg_list:
                    eg_to_crystal_system[eg_num] = cs_en
                    crystal_system_to_egs[cs_en].append(eg_num)

    # 排序 CRYSTAL_SYSTEM_TO_EGS
    for cs in crystal_system_to_egs:
        crystal_system_to_egs[cs] = sorted(set(crystal_system_to_egs[cs]))

    return {
        'EG_TO_SG_NUMS': eg_to_sg_nums,
        'SG_NUM_TO_NAME': sg_num_to_name,
        'EG_TO_SG_NAMES': eg_to_sg_names,
        'EG_TO_CRYSTAL_SYSTEM': eg_to_crystal_system,
        'CRYSTAL_SYSTEM_TO_EGS': crystal_system_to_egs,
    }


# =============================================================================
# 模块级单例：默认 Reference 路径
# =============================================================================
_DEFAULT_REFERENCE_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'Reference')
)

_mappings_cache = None


def get_mappings(reference_dir: str = None, force_reload: bool = False) -> Dict:
    """
    获取映射表（带缓存）。

    Args:
        reference_dir: str - Reference/ 目录，默认使用模块默认路径
        force_reload: bool - 是否强制重新加载

    Returns:
        dict - 同 load_mappings() 返回值
    """
    global _mappings_cache
    if reference_dir is None:
        reference_dir = _DEFAULT_REFERENCE_DIR
    if _mappings_cache is None or force_reload:
        _mappings_cache = load_mappings(reference_dir)
    return _mappings_cache


def get_sg_nums_for_eg(eg_num: int) -> List[int]:
    """获取某 EG 包含的所有 SG 编号"""
    return get_mappings()['EG_TO_SG_NUMS'].get(eg_num, [])


def get_sg_names_for_eg(eg_num: int) -> List[str]:
    """获取某 EG 包含的所有 SG 名称"""
    return get_mappings()['EG_TO_SG_NAMES'].get(eg_num, [])


def get_crystal_system_for_eg(eg_num: int) -> str:
    """获取某 EG 对应的晶系（英文名）"""
    return get_mappings()['EG_TO_CRYSTAL_SYSTEM'].get(eg_num, 'orthorhombic')


def get_sg_name(sg_num: int) -> str:
    """SG 编号 → SG 符号"""
    return get_mappings()['SG_NUM_TO_NAME'].get(sg_num, f'Unknown({sg_num})')


def get_egs_for_crystal_system(cs_name: str) -> List[int]:
    """晶系名称（英文） → EG 编号列表"""
    return get_mappings()['CRYSTAL_SYSTEM_TO_EGS'].get(cs_name, [])


if __name__ == '__main__':
    # 自测：打印 EG1, EG8, EG85 的信息
    for eg in [1, 8, 41, 72, 78, 85]:
        print(f"EG{eg}: crystal_system={get_crystal_system_for_eg(eg)}, "
              f"SG_nums={get_sg_nums_for_eg(eg)}, SG_names={get_sg_names_for_eg(eg)}")
