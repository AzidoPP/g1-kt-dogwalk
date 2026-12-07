"""生成 / 重新生成全部 KT 轨迹（带时间戳的 JSON）。

    .venv/Scripts/python.exe sim/scripts/generate_trajectories.py [--force]
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g1_kt_sim import build_all, load_config  # noqa: E402
from g1_kt_sim.kt_behavior import TRAJ_DIR  # noqa: E402


def main() -> int:
    force = "--force" in sys.argv
    cfg = load_config()
    trajs = build_all(cfg, save=True)
    print(f"轨迹目录：{TRAJ_DIR}")
    print(f"共 {len(trajs)} 条，每组固定初始位置 G1={trajs['sniff_then_dash'].start_g1} "
          f"KT={trajs['sniff_then_dash'].start_kt}\n")
    print(f"{'名称':<20} {'组别':<9} {'帧数':>5} {'时长':>7} {'最大单步位移':>13} 行为分布")
    for name, t in trajs.items():
        md = max(math.hypot(t.frames[i + 1].x - t.frames[i].x,
                            t.frames[i + 1].y - t.frames[i].y)
                 for i in range(len(t.frames) - 1))
        c = Counter(f.behavior for f in t.frames)
        top = ",".join(f"{k}:{v}" for k, v in c.most_common(4))
        print(f"{name:<20} {t.split:<9} {len(t.frames):>5} {t.duration:>6.1f}s "
              f"{md:>12.4f}m  {top}")
    # 约束校验
    vmax = float(cfg["kt"]["v_max"]) * float(cfg["sim"]["dt"]) * 1.01
    bad = [(name, md) for name, t in trajs.items()
           if max(math.hypot(t.frames[i + 1].x - t.frames[i].x,
                             t.frames[i + 1].y - t.frames[i].y)
                  for i in range(len(t.frames) - 1)) > vmax]
    print(f"\n位置连续性校验（单步 ≤ {vmax:.4f} m）：{'通过' if not bad else bad}")
    print("四条固定演示：闻嗅后冲远 / 贴边横穿 / 遮挡后回来 / 靠近地垫")
    print("留出评估轨迹（训练未见过）：" +
          ", ".join(k for k, v in trajs.items() if v.split == "holdout"))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
