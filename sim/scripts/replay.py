"""可复现回放入口：任意轨迹 / 规则 / PPO / 并排对比 / 录屏。

    # 30–60 s 并排可复现回放（默认 45 s，20 fps）
    .venv/Scripts/python.exe sim/scripts/replay.py --scene sniff_then_dash \
        --mode compare --no-window --record sim/artifacts/reports/replay.mp4

    # 打开窗口现场演示
    .venv/Scripts/python.exe sim/scripts/replay.py --scene mat_approach --mode baseline
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="可复现回放")
    ap.add_argument("--scene", default="sniff_then_dash")
    ap.add_argument("--mode", default="baseline", choices=["baseline", "ppo", "compare"])
    ap.add_argument("--model", default="sim/artifacts/checkpoints/ppo_final.zip")
    ap.add_argument("--record", default=None)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()

    if args.no_window:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    from g1_kt_sim import ensure_trajectories, load_config
    from g1_kt_sim.viz import Viewer, baseline_controller, ppo_controller

    cfg = load_config()
    trajs = ensure_trajectories(cfg)
    if args.scene not in trajs:
        print(f"未知轨迹 {args.scene}；可用：{', '.join(sorted(trajs))}")
        return 2

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT.parent / args.model

    if args.mode == "baseline":
        controllers = [baseline_controller(cfg)]
    elif args.mode == "ppo":
        if not model_path.exists():
            print(f"找不到权重 {model_path}")
            return 2
        controllers = [ppo_controller(str(model_path), cfg)]
    else:
        if not model_path.exists():
            print(f"找不到权重 {model_path}")
            return 2
        controllers = [baseline_controller(cfg), ppo_controller(str(model_path), cfg)]

    record = args.record
    if record and not Path(record).is_absolute():
        record = str(ROOT.parent / record)
    print(f"[回放] 场景={args.scene} 模式={args.mode} 种子={args.seed} "
          f"时长≤{args.seconds:.0f}s 窗口={'关' if args.no_window else '开'} "
          f"录屏={record or '无'}")
    viewer = Viewer(cfg, trajs, controllers, args.scene, record=record,
                    headless=args.no_window, speed=args.speed, loop=args.loop,
                    max_seconds=args.seconds, seed=args.seed)
    res = viewer.run()
    print(f"[完成] 画面帧数={res['frames']} 视频时长={res['seconds']}s "
          f"策略数={len(controllers)}")
    for i, m in enumerate(res["metrics"]):
        print(f"  {controllers[i]['label']}：可见 {m.get('visible_ratio', 0) * 100:.1f}% "
              f"超绳长 {m.get('overrun_count', 0)} 次 "
              f"累计奖励 {m.get('total_reward', 0):+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
