"""交付一：规则基线的可录屏俯视界面。

    # 打开窗口（现场演示）
    .venv/Scripts/python.exe sim/scripts/run_baseline.py --scene sniff_then_dash

    # 无窗口录屏（回放出 45 s / 20 fps 的 MP4）
    .venv/Scripts/python.exe sim/scripts/run_baseline.py --scene sniff_then_dash \
        --no-window --record sim/artifacts/reports/baseline_sniff_then_dash.mp4

按键：1–4 切关卡，空格暂停，R 重播，T 模拟人工接管，S 截图，+/- 调速，ESC 退出。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="规则基线可视化")
    ap.add_argument("--scene", default="sniff_then_dash",
                    help="sniff_then_dash / edge_cross / occlusion_return / mat_approach 或轨迹名")
    ap.add_argument("--record", default=None, help="输出 MP4 路径")
    ap.add_argument("--no-window", action="store_true", help="无窗口（服务端录屏）")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=45.0, help="最长录制秒数")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--regen", action="store_true", help="强制重新生成 KT 轨迹")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    if args.no_window:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    from g1_kt_sim import ensure_trajectories, load_config
    from g1_kt_sim.viz import Viewer, baseline_controller

    cfg = load_config()
    trajs = ensure_trajectories(cfg, force=args.regen)
    if args.scene not in trajs:
        print(f"未知场景 {args.scene}；可用：{', '.join(sorted(trajs)[:8])} ...")
        return 2
    print(f"[规则基线] 场景={args.scene} 轨迹帧数={len(trajs[args.scene].frames)} "
          f"录屏={args.record or '无'} 窗口={'关' if args.no_window else '开'}")
    viewer = Viewer(cfg, trajs, [baseline_controller(cfg)], args.scene,
                    record=args.record, headless=args.no_window, speed=args.speed,
                    loop=args.loop, max_seconds=args.seconds, seed=args.seed)
    res = viewer.run()
    m = res["metrics"][0]
    print(f"[完成] 画面帧数={res['frames']} 视频时长={res['seconds']}s "
          f"可见占比={m.get('visible_ratio', 0):.3f} "
          f"超绳长={m.get('overrun_count', 0)}次 ({m.get('overrun_time', 0):.2f}s) "
          f"累计奖励={m.get('total_reward', 0):.2f}")
    if args.record:
        print(f"[视频] {Path(args.record).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
