"""Gymnasium 环境自检 + 一整回合随机动作 smoke test。

    .venv/Scripts/python.exe sim/scripts/check_env.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gymnasium.utils.env_checker import check_env  # noqa: E402

from g1_kt_sim import load_config, load_trajectory, trajectory_path  # noqa: E402
from g1_kt_sim.baseline import RuleBaseline  # noqa: E402
from g1_kt_sim.env import G1KTEnv  # noqa: E402


def main() -> int:
    cfg = load_config()
    traj = load_trajectory(trajectory_path("sniff_then_dash"))
    env = G1KTEnv(cfg, traj, randomize=False)
    print("[1/3] check_env ...")
    check_env(env.unwrapped, warn=True, skip_render_check=True)
    print("      PASS: observation_space / action_space / reset / step 均符合 Gymnasium API")

    print("[2/3] 随机动作跑完整回合 ...")
    obs, info = env.reset(seed=20261207)
    done = False
    steps = 0
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        done = term or trunc
        steps += 1
    m = info["metrics"]
    print(f"      steps={steps} t={info['t']:.2f}s obs_dim={obs.shape[0]} "
          f"visible_ratio={m['visible_ratio']:.3f} reward={m['total_reward']:.2f}")
    print(f"      events={len(m['events'])} overrun={m['overrun_count']} "
          f"collision={m['collision_count']} shield_blocks={m['shield_blocks']}")

    print("[3/3] 规则基线跑完整回合（同一轨迹、同一种子）...")
    obs, info = env.reset(seed=20261207)
    policy = RuleBaseline(cfg)
    policy.reset()
    done = False
    steps = 0
    while not done:
        a = policy.predict(info)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        steps += 1
    m = info["metrics"]
    print(f"      steps={steps} visible_ratio={m['visible_ratio']:.3f} "
          f"overrun={m['overrun_count']} ({m['overrun_time']:.2f}s) "
          f"idle_in_comfort={m['idle_move_time_in_comfort']:.2f}s "
          f"reward={m['total_reward']:.2f}")
    print(f"      rule decisions={policy.decisions}")
    print("PASS: Gymnasium 环境自检与规则基线 smoke test 通过")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
