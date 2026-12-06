"""SP-MLSWM：五链路共享—私有建模范式与 RQ1–RQ6 统一实验实现。

本包把原 ``sp_mlswm_final_bundle`` 下 7 个并列子包
（``sp_mlswm_gated_graph`` / ``sp_mlswm_physics_gated`` / ``sp_mlswm_baselines`` /
``sp_mlswm_bigru`` / ``sp_mlswm_rq34`` / ``sp_mlswm_rq345`` /
``sp_mlswm_final_validation``）合并为一个包：

    sp_mlswm.config      统一配置（单一 JSON + 命令行覆盖）
    sp_mlswm.data        五链路仿真数据、物理观测量、划分与视图
    sp_mlswm.models      统一模型（含全部消融变体）与 5 个强基线
    sp_mlswm.losses      Gaussian NLL + 私有物理约束
    sp_mlswm.metrics     NMSE / 级联 AUROC-F1 / 线性探针 / 集成权重
    sp_mlswm.trainer     唯一的训练、早停、评估引擎
    sp_mlswm.experiments RQ1–RQ6 与最终流水线
    sp_mlswm.report      汇总 JSON 与 report.md

典型用法::

    python -m sp_mlswm                # 跑完整流水线（RQ1–RQ6 + 基线 + 报告）
    python -m sp_mlswm all --quick    # 小规模冒烟（约 1–2 分钟）
    python -m sp_mlswm rq3 rq4        # 只跑指定阶段
"""

from .config import Config, load_config
from .data import ExperimentData, Split, build_dataset, split_indices
from .models import build_baseline, build_model, build_named_model
from .trainer import evaluate, train

__version__ = "2.0.0"

__all__ = [
    "Config",
    "ExperimentData",
    "Split",
    "build_baseline",
    "build_dataset",
    "build_model",
    "build_named_model",
    "evaluate",
    "load_config",
    "split_indices",
    "train",
]
