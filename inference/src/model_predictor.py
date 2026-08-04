# -*- coding: utf-8 -*-
"""
模型推理模块：加载 Phase_5 分类器 + 7 个晶系回归器，输出 Top5 EG + 晶胞参数。

架构（与 Phase_5/src/evaluation.py 行 80-145 一致）：
    1. 分类器完整前向：embedding → cnn → transformer → classifier → 101 类 logits
    2. softmax → topk(k=5) → top5_eg_indices (0-100)
    3. 通过 eg_idx_to_eg_num.json 映射 → eg_num (1-101)
    4. EG_TO_CRYSTAL_SYSTEM[eg_num] → cs_name
    5. 调对应晶系回归器：reg(x_embed, mask) → raw_output (num_optimizable 维)
    6. 按 CRYSTAL_SYSTEM_FILL_RULE 扩展为 6 维 {a, b, c, α, β, γ}

注意：
    - 模型输出 idx (0-100) ≠ EG 编号 (1-101)，必须用映射表转换
    - 7 个独立回归器只输出可优化参数，需手动扩展为 6 维
    - 推理时 dropout=0（model.eval() 已保证）
"""
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

from .eg_sg_mapping import (
    get_sg_nums_for_eg,
    get_sg_names_for_eg,
    get_crystal_system_for_eg,
)

# =============================================================================
# 路径常量
# =============================================================================
INFERENCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(INFERENCE_DIR)
PHASE5_SRC = os.path.join(PROJECT_ROOT, 'Phase_5', 'src')

# 将 Phase_5/src 加入 sys.path 以导入模型类
if PHASE5_SRC not in sys.path:
    sys.path.insert(0, PHASE5_SRC)

# 导入 Phase_5 模型类
from model import ClassificationModel, MultiFeatureEmbedding  # noqa: E402
from cubic_regressor import CubicRegressor  # noqa: E402
from tetragonal_regressor import TetragonalRegressor  # noqa: E402
from hexagonal_regressor import HexagonalRegressor  # noqa: E402
from trigonal_regressor import TrigonalRegressor  # noqa: E402
from orthorhombic_regressor import OrthorhombicRegressor  # noqa: E402
from monoclinic_regressor import MonoclinicRegressor  # noqa: E402
from triclinic_regressor import TriclinicRegressor  # noqa: E402
from preprocessor import preprocess_single_sample  # noqa: E402


# =============================================================================
# 晶系 → 回归器配置（类名、权重相对路径、输出维度、可优化参数顺序）
# =============================================================================
CRYSTAL_SYSTEM_TO_REGRESSOR_CONFIG = {
    'cubic':          {'class': CubicRegressor,          'weight': 'models_cubic/best_cubic_regressor.pth',           'dim': 1, 'params': ['a']},
    'tetragonal':     {'class': TetragonalRegressor,     'weight': 'models_tetragonal/best_tetragonal_regressor.pth',  'dim': 2, 'params': ['a', 'c']},
    'hexagonal':      {'class': HexagonalRegressor,      'weight': 'models_hexagonal/best_hexagonal_regressor.pth',    'dim': 2, 'params': ['a', 'c']},
    'trigonal':       {'class': TrigonalRegressor,       'weight': 'models_trigonal/best_trigonal_regressor.pth',      'dim': 2, 'params': ['a', 'c']},
    'orthorhombic':   {'class': OrthorhombicRegressor,   'weight': 'models_orthorhombic/best_orthorhombic_regressor.pth', 'dim': 3, 'params': ['a', 'b', 'c']},
    'monoclinic':     {'class': MonoclinicRegressor,     'weight': 'models_monoclinic/best_monoclinic_regressor.pth',   'dim': 4, 'params': ['a', 'b', 'c', 'beta']},
    'triclinic':      {'class': TriclinicRegressor,      'weight': 'models_triclinic/best_triclinic_regressor.pth',     'dim': 6, 'params': ['a', 'b', 'c', 'alpha', 'beta', 'gamma']},
}

# 晶系 → 6 维补全规则（与 Phase_5/src/regressors.py:_apply_constraint_expansion 一致）
CRYSTAL_SYSTEM_FILL_RULE = {
    'cubic':          {'a': 'out[0]', 'b': 'a',    'c': 'a',    'alpha': 90.0, 'beta': 90.0,  'gamma': 90.0},
    'tetragonal':     {'a': 'out[0]', 'b': 'a',    'c': 'out[1]','alpha': 90.0, 'beta': 90.0,  'gamma': 90.0},
    'hexagonal':      {'a': 'out[0]', 'b': 'a',    'c': 'out[1]','alpha': 90.0, 'beta': 90.0,  'gamma': 120.0},
    'trigonal':       {'a': 'out[0]', 'b': 'a',    'c': 'out[1]','alpha': 90.0, 'beta': 90.0,  'gamma': 120.0},  # hex setting
    'orthorhombic':   {'a': 'out[0]', 'b': 'out[1]','c': 'out[2]','alpha': 90.0, 'beta': 90.0,  'gamma': 90.0},
    'monoclinic':     {'a': 'out[0]', 'b': 'out[1]','c': 'out[2]','alpha': 90.0, 'beta': 'out[3]','gamma': 90.0},
    'triclinic':      {'a': 'out[0]', 'b': 'out[1]','c': 'out[2]','alpha': 'out[3]','beta': 'out[4]','gamma': 'out[5]'},
}


def _fill_cell_params(cs_name, raw_output):
    """
    将回归器原始输出扩展为完整 6 维晶胞参数。

    Args:
        cs_name: str - 晶系名称
        raw_output: np.ndarray - 回归器原始输出 (num_optimizable,)

    Returns:
        dict: {'a': float, 'b': float, 'c': float,
               'alpha': float, 'beta': float, 'gamma': float}
    """
    rule = CRYSTAL_SYSTEM_FILL_RULE[cs_name]
    params = {}

    # 先填充可优化参数（从 raw_output）
    for key, val in rule.items():
        if isinstance(val, str) and val.startswith('out['):
            idx = int(val[4])  # 'out[0]' → 0
            params[key] = float(raw_output[idx])

    # 再填充派生参数（b=a 等）
    for key, val in rule.items():
        if isinstance(val, str) and not val.startswith('out['):
            params[key] = params[val]
        elif isinstance(val, (int, float)):
            params[key] = float(val)

    # 确保晶胞边长为正数
    for key in ['a', 'b', 'c']:
        if params.get(key, 0) <= 0:
            params[key] = abs(params[key]) if params[key] != 0 else 10.0

    # 确保角度在合理范围内
    for key in ['alpha', 'beta', 'gamma']:
        if params.get(key, 90.0) < 50.0:
            params[key] = 90.0
        elif params.get(key, 90.0) > 130.0:
            params[key] = 90.0

    return params


class XRDIndexingPredictor:
    """
    XRD 指标化推理器：1 个分类器 + 7 个晶系回归器。

    用法：
        predictor = XRDIndexingPredictor()
        top5_results = predictor.predict(peaks_df, top_k=5)
    """

    def __init__(self,
                 classifier_path=None,
                 regressors_root=None,
                 eg_idx_mapping_path=None,
                 device='cpu'):
        """
        Args:
            classifier_path: str - 分类器权重路径
                默认: Phase_5/models_cls_20260611/best_classifier.pth
            regressors_root: str - 7 个回归器权重的根目录
                默认: Phase_5（权重在 models_<晶系>/ 下）
            eg_idx_mapping_path: str - eg_idx→eg_num 映射 JSON
                默认: inference/config/eg_idx_to_eg_num.json
            device: str - 'cpu' 或 'cuda'
        """
        self.device = torch.device(device)

        # 默认路径
        if classifier_path is None:
            classifier_path = os.path.join(PROJECT_ROOT, 'Phase_5', 'models_cls_20260611', 'best_classifier.pth')
        if regressors_root is None:
            regressors_root = os.path.join(PROJECT_ROOT, 'Phase_5')
        if eg_idx_mapping_path is None:
            eg_idx_mapping_path = os.path.join(INFERENCE_DIR, 'config', 'eg_idx_to_eg_num.json')

        # 1. 加载 eg_idx → eg_num 映射
        with open(eg_idx_mapping_path, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        self.idx_to_eg_num = {int(k): v for k, v in mapping['idx_to_eg_num'].items()}

        # 2. 加载分类器
        # 分类器权重文件结构：可能是纯 state_dict，也可能是 {embedding_state_dict, classifier_state_dict}
        self.classifier = ClassificationModel(d_model=256, num_eg=101)
        cls_state = torch.load(classifier_path, map_location=self.device, weights_only=True)
        if isinstance(cls_state, dict) and 'embedding_state_dict' in cls_state:
            # 嵌套结构：分类器有自己的 embedding（联合训练时）
            self.classifier.load_state_dict(cls_state.get('classifier_state_dict', cls_state.get('model_state_dict')))
            # 如果有 embedding_state_dict 也加载
            if 'embedding_state_dict' in cls_state:
                self.classifier.embedding.load_state_dict(cls_state['embedding_state_dict'])
        else:
            # 纯 state_dict
            self.classifier.load_state_dict(cls_state)
        self.classifier.to(self.device)
        self.classifier.eval()
        print(f"[XRDIndexingPredictor] 分类器已加载: {os.path.basename(classifier_path)}")

        # 3. 加载 7 个晶系回归器（每个含独立 embedding + regressor）
        # 因为 7 个回归器是独立训练的，每个有自己的 embedding，需分别加载
        self.regressors = {}  # cs_name -> regressor module
        self.regressor_embeddings = {}  # cs_name -> MultiFeatureEmbedding module
        for cs_name, cfg in CRYSTAL_SYSTEM_TO_REGRESSOR_CONFIG.items():
            RegClass = cfg['class']
            reg = RegClass(d_model=256, dropout=0.0)  # 推理时 dropout=0
            embedding = MultiFeatureEmbedding(d_model=256)
            weight_path = os.path.join(regressors_root, cfg['weight'])
            state_dict = torch.load(weight_path, map_location=self.device, weights_only=True)
            # 加载 embedding
            if 'embedding_state_dict' in state_dict:
                embedding.load_state_dict(state_dict['embedding_state_dict'])
            # 加载 regressor
            reg_state = state_dict.get('regressor_state_dict', state_dict.get('model_state_dict'))
            reg.load_state_dict(reg_state)
            reg.to(self.device)
            reg.eval()
            embedding.to(self.device)
            embedding.eval()
            self.regressors[cs_name] = reg
            self.regressor_embeddings[cs_name] = embedding
        print(f"[XRDIndexingPredictor] 7 个晶系回归器已加载（各含独立 embedding）: {regressors_root}")

    def _prepare_input(self, peaks_df):
        """
        将实验峰值表转为模型输入张量。

        Args:
            peaks_df: pd.DataFrame - 列 ['2theta', 'd', 'I', 'FWHM']

        Returns:
            dict 含 theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
                所有值为 torch.Tensor (1, 20)
        """
        # 转为 preprocess_single_sample 期望的格式
        # 注意：preprocessor 内部会再算 d²，所以这里只传 theta, intensity, fwhm
        peaks = {
            'theta': peaks_df['2theta'].values.astype(np.float32),
            'intensity': peaks_df['I'].values.astype(np.float32),
            'fwhm': peaks_df['FWHM'].values.astype(np.float32),
        }

        # 按强度降序排序（与训练数据一致，训练数据在 preprocessor.py 的 process_peaks() 中按强度降序）
        # 这是关键：训练时模型学习的是"强度最强的前20个峰"的特征模式
        if len(peaks['intensity']) > 0:
            sorted_indices = np.argsort(peaks['intensity'])[::-1]
            peaks['theta'] = peaks['theta'][sorted_indices]
            peaks['intensity'] = peaks['intensity'][sorted_indices]
            peaks['fwhm'] = peaks['fwhm'][sorted_indices]

        # 预处理（排序、截取/填充至 20 个峰、归一化）
        processed = preprocess_single_sample(peaks, max_peaks=20)

        # 转 torch 张量，添加 batch 维度
        result = {
            'theta_norm': torch.tensor(processed['theta_norm'], dtype=torch.float32).unsqueeze(0).to(self.device),
            'intensity_norm': torch.tensor(processed['intensity_norm'], dtype=torch.float32).unsqueeze(0).to(self.device),
            'fwhm_norm': torch.tensor(processed['fwhm_norm'], dtype=torch.float32).unsqueeze(0).to(self.device),
            'd_squared_norm': torch.tensor(processed['d_squared_norm'], dtype=torch.float32).unsqueeze(0).to(self.device),
            'mask': torch.tensor(processed['mask'], dtype=torch.float32).unsqueeze(0).to(self.device),
        }
        return result

    def predict(self, peaks_df, top_k=5, min_probability=0.5):
        """
        对实验峰值表执行分类 + 回归推理。

        Args:
            peaks_df: pd.DataFrame - 列 ['2theta', 'd', 'I', 'FWHM']
            top_k: int - 返回 Top-K 结果，默认 5
            min_probability: float - 概率阈值，仅保留 probability > min_probability 的候选
                默认 0.5（仅保留置信度 >50% 的候选）。
                设为 0.0 则不筛选，返回全部 Top-K。
                后续步骤（理论峰/hkl/精修）仅针对筛选后的 Top-N。

        Returns:
            list[dict]，每项含：
                'rank': int (1-based，筛选后重新编号)
                'eg_num': int (1-101)
                'eg_label': str ('EG29')
                'probability': float (0-1)
                'crystal_system': str
                'cell_params_initial': dict {a, b, c, alpha, beta, gamma}
                'sg_nums': list[int]
                'sg_names': list[str]
        """
        if len(peaks_df) == 0:
            # 空峰值表返回空列表而非抛异常，由 pipeline 决定如何处理
            return []

        # 1. 准备输入
        inputs = self._prepare_input(peaks_df)

        with torch.no_grad():
            # 2. 分类器前向（用分类器自己的 embedding）
            x_embed_cls = self.classifier.embedding(
                inputs['theta_norm'],
                inputs['intensity_norm'],
                inputs['fwhm_norm'],
                inputs['d_squared_norm'],
                inputs['mask'],
            )  # (1, 20, 256)
            x_cnn = self.classifier.cnn(x_embed_cls)  # (1, 20, 256)
            x_t = self.classifier.transformer(x_cnn, inputs['mask'])  # (1, 20, 256)
            pred_eg = self.classifier.classifier(x_t, inputs['mask'])  # (1, 101)

            # 3. softmax + topk
            probs = F.softmax(pred_eg, dim=-1)  # (1, 101)
            topk = torch.topk(probs, k=top_k, dim=-1)  # topk.indices: (1, top_k)
            top5_indices = topk.indices.squeeze(0).cpu().numpy()  # (top_k,)
            top5_probs = topk.values.squeeze(0).cpu().numpy()  # (top_k,)

            # 4. 对每个 Top-K EG 调对应晶系回归器
            # 注意：7 个回归器独立训练，每个用自己的 embedding
            results = []
            for rank, (eg_idx, prob) in enumerate(zip(top5_indices, top5_probs), 1):
                eg_num = self.idx_to_eg_num[int(eg_idx)]
                eg_label = f'EG{eg_num}'
                cs_name = get_crystal_system_for_eg(eg_num)

                # 用该晶系回归器自己的 embedding 重新计算 x_embed
                # （因为回归器训练时有独立的 embedding，与分类器的 embedding 权重不同）
                embedding = self.regressor_embeddings[cs_name]
                x_embed_reg = embedding(
                    inputs['theta_norm'],
                    inputs['intensity_norm'],
                    inputs['fwhm_norm'],
                    inputs['d_squared_norm'],
                    inputs['mask'],
                )  # (1, 20, 256)

                # 调对应晶系回归器
                reg = self.regressors[cs_name]
                raw_output = reg(x_embed_reg, inputs['mask'])  # (1, num_optimizable)
                raw_output = raw_output.squeeze(0).cpu().numpy()  # (num_optimizable,)

                # 扩展为 6 维
                cell_params = _fill_cell_params(cs_name, raw_output)

                # 查询 SG 列表
                sg_nums = get_sg_nums_for_eg(eg_num)
                sg_names = get_sg_names_for_eg(eg_num)

                results.append({
                    'rank': rank,
                    'eg_num': eg_num,
                    'eg_label': eg_label,
                    'probability': float(prob),
                    'crystal_system': cs_name,
                    'cell_params_initial': cell_params,
                    'sg_nums': sg_nums,
                    'sg_names': sg_names,
                })

        # 5. 概率筛选：仅保留 probability > min_probability 的候选
        if min_probability > 0.0:
            filtered = [r for r in results if r['probability'] > min_probability]
            # 重新编号 rank
            for new_rank, r in enumerate(filtered, 1):
                r['rank'] = new_rank
            results = filtered

        return results


if __name__ == '__main__':
    # 自测：对 ABW_xrd.xyd 运行完整推理
    import sys as _sys
    _sys.path.insert(0, INFERENCE_DIR)
    from src.data_loader import load_xyd
    from src.peak_extraction import extract_peaks

    xyd_path = os.path.join(PROJECT_ROOT, 'SimXRD_IZA', 'SimXRD_IZA', 'ABW_xrd.xyd')
    print(f"加载文件: {xyd_path}")
    df = load_xyd(xyd_path)
    print(f"数据点: {len(df)}")

    print("\n寻峰...")
    peaks_df, intermediate = extract_peaks(df['2theta'].values, df['intensity'].values,
                                            return_intermediate=True)
    print(f"寻到 {len(peaks_df)} 个峰")

    print("\n加载模型并推理（默认 min_probability=0.5）...")
    predictor = XRDIndexingPredictor()
    top5 = predictor.predict(peaks_df, top_k=5)

    print(f"\n=== 筛选后 Top-N 推理结果（共 {len(top5)} 个）===")
    for r in top5:
        cp = r['cell_params_initial']
        print(f"#{r['rank']} {r['eg_label']} (p={r['probability']:.4f}) "
              f"[{r['crystal_system']}] "
              f"a={cp['a']:.3f} b={cp['b']:.3f} c={cp['c']:.3f} "
              f"α={cp['alpha']:.1f}° β={cp['beta']:.1f}° γ={cp['gamma']:.1f}° "
              f"| SGs: {len(r['sg_nums'])} 个")
