"""G1 遛 TianRacer KT · 纯二维强化学习仿真包。

模块层次：
  config        配置 / 仿真假设 / 范围随机化
  geometry      场地、软障碍、禁入区、视线遮挡、净空、碰撞
  kt_behavior   KT 行为状态机与带时间戳的可复现轨迹
  g1_dynamics   G1 平面位姿、起步等待、加减速、转向率、停车惯性
  camera        头部 RGB 视锥、盲区、遮挡、延迟、漏检、扰动、深度有效性
  leash         虚拟牵引绳、舒适带、超绳长失败、绕身风险
  action_shield 规则与 PPO 共用的唯一运动出口（动作限制层）
  rewards       分项奖励
  env           Gymnasium 环境
  baseline      带迟滞的规则基线
  metrics       评估指标累计
  viz           Pygame 俯视可录屏界面
"""
from .config import DEFAULT_CONFIG_PATH, ROOT, SIM_ASSUMPTIONS, load_config, randomize_config
from .geometry import Field, wrap_angle
from .kt_behavior import (KTTrajectory, build_all, ensure_trajectories, load_all,
                          load_trajectory, trajectory_path)

__all__ = [
    "DEFAULT_CONFIG_PATH", "ROOT", "SIM_ASSUMPTIONS", "load_config", "randomize_config",
    "Field", "wrap_angle", "KTTrajectory", "build_all", "ensure_trajectories",
    "load_all", "load_trajectory", "trajectory_path",
]
__version__ = "0.1.0"
