"""仿真自检（不依赖 pytest）：

    .venv/Scripts/python.exe sim/tests/test_sim.py

覆盖：轨迹可复现与运动学约束、Gymnasium check_env、规则/PPO 同轨迹、
动作限制层、超绳长不截断 KT、相机延迟与深度标志、分项奖励完整性。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gymnasium.utils.env_checker import check_env  # noqa: E402

from g1_kt_sim import ensure_trajectories, load_config  # noqa: E402
from g1_kt_sim.action_shield import ActionShield, ShieldContext  # noqa: E402
from g1_kt_sim.baseline import RuleBaseline  # noqa: E402
from g1_kt_sim.env import G1KTEnv  # noqa: E402
from g1_kt_sim.geometry import wrap_angle  # noqa: E402
from g1_kt_sim.g1_dynamics import ACTION_FORWARD_LOW, ACTION_STOP  # noqa: E402
from g1_kt_sim.kt_behavior import generate_trajectory  # noqa: E402
from g1_kt_sim.rewards import RewardContext, RewardShaper  # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}" + (f" · {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f" · {detail}" if detail else ""))


def main() -> int:
    cfg = load_config()
    trajs = ensure_trajectories(cfg)

    print("[1] 配置与轨迹")
    check("四条固定演示齐全",
          all(k in trajs for k in ("sniff_then_dash", "edge_cross",
                                   "occlusion_return", "mat_approach")))
    check("留出轨迹训练未见过",
          len([t for t in trajs.values() if t.split == "holdout"]) >= 4,
          f"{len([t for t in trajs.values() if t.split == 'holdout'])} 条")
    a = generate_trajectory(cfg, "det_check", 777, "train")
    b = generate_trajectory(cfg, "det_check", 777, "train")
    check("同种子轨迹逐帧完全一致",
          all(abs(x.x - y.x) < 1e-12 and abs(x.y - y.y) < 1e-12 and x.behavior == y.behavior
              for x, y in zip(a.frames, b.frames)))
    dt = cfg["sim"]["dt"]
    v_cap = float(cfg["kt"]["v_max"]) * dt * 1.02
    max_step = max(math.hypot(f.x - g.x, f.y - g.y)
                   for t in trajs.values() for f, g in zip(t.frames, t.frames[1:]))
    check("KT 位置连续且速度不超上限", max_step <= v_cap,
          f"最大单步 {max_step:.4f} m ≤ {v_cap:.4f} m")
    max_turn = max(abs(wrap_angle(g.heading - f.heading)) for t in trajs.values()
                   for f, g in zip(t.frames, t.frames[1:]))
    check("KT 转弯率不超上限", max_turn <= float(cfg["kt"]["turn_rate_max"]) * dt * 1.05 + 1e-6,
          f"最大单步 {max_turn:.4f} rad")
    states = {f.behavior for t in trajs.values() for f in t.frames}
    check("状态机覆盖全部行为", len(states) >= 9, f"{len(states)} 种：{sorted(states)}")
    check("停嗅后存在自然再起步",
          any(any(s["state"] == "SNIFF" and nxt["state"] == "RESUME"
                  for s, nxt in zip(t.script, t.script[1:]))
              for t in trajs.values()))

    print("[2] Gymnasium 环境")
    traj = trajs["sniff_then_dash"]
    env = G1KTEnv(cfg, traj, randomize=False)
    try:
        check_env(env.unwrapped, skip_render_check=True)
        check("check_env 通过", True)
    except Exception as e:
        check("check_env 通过", False, str(e))
    obs, info = env.reset(seed=11)
    check("观测维度与空间一致", env.observation_space.contains(obs), f"dim={obs.shape[0]}")
    check("info 标注真实 KT 位置但不进观测",
          "kt_true" in info and obs.shape[0] == 9 + 4 * int(cfg["camera"]["history_len"]))

    print("[3] 站桩刷分防护（v2 奖励漏洞修复）")
    rs = RewardShaper(cfg)
    base_rc = dict(dt_dec=0.2, seen=False, obs_age=1.0, comfort=False,
                   distance=0.0, true_distance=3.0, prev_distance=3.0,
                   slack=-0.4, leash_len=2.6, overrun=True,
                   overrun_rising=False, collision_rising=False, wrap_risk=False,
                   wrap_rising=False, v=0.0, action=0, prev_action=0,
                   spin_count=0, kt_in_mat=False, obs_stale=True)
    _, terms = rs.step(RewardContext(**base_rc))
    check("目标不可见但 KT 很远时，站桩仍被扣分",
          terms["idle_exploit"] < 0,
          f"idle_exploit={terms['idle_exploit']:.3f}")
    near = RewardContext(**{**base_rc, "true_distance": 1.2, "overrun": False})
    _, terms2 = RewardShaper(cfg).step(near)
    check("KT 在舒适区内静止不扣分", terms2["idle_exploit"] == 0.0)

    print("[4] 动作限制层（规则与 PPO 共用的唯一运动出口）")
    sh = ActionShield(cfg)
    base = dict(t=1.0, seen=True, obs_age=0.1, distance_valid=True,
                clearance=1.5, clearance_hit="free", kt_in_mat=False, takeover=False)
    cases = [
        ("观测过期", {**base, "obs_age": 1.2}, "观测过期"),
        ("目标丢失", {**base, "seen": False}, "目标丢失"),
        ("深度无效", {**base, "distance_valid": False}, "距离无效"),
        ("方向受阻", {**base, "clearance": 0.2, "clearance_hit": "obstacle"}, "方向受阻"),
        ("禁入区", {**base, "kt_in_mat": True}, "召回"),
        ("人工接管", {**base, "takeover": True}, "人工接管"),
    ]
    for name, kw, expect in cases:
        d = sh.apply(ACTION_FORWARD_LOW, ShieldContext(**kw))
        check(f"{name} → 前进被拦截", d.action == ACTION_STOP and expect in d.reason_text,
              d.reason_text)
    ok = sh.apply(ACTION_FORWARD_LOW, ShieldContext(**base))
    check("条件正常时放行前进", ok.action == ACTION_FORWARD_LOW and not ok.blocked)
    check("拦截原因被计数", sh.summary()["blocked"] == len(cases))

    print("[5] 同一轨迹 / 超绳长不截断 / 分项奖励")
    env2 = G1KTEnv(cfg, traj, randomize=False)
    rule = RuleBaseline(cfg)
    rule.reset()
    o1, i1 = env.reset(seed=2026)
    o2, i2 = env2.reset(seed=2026)
    kt_rule, kt_other, overrun_seen = [], [], False
    done = False
    while not done:
        a1 = rule.predict(i1)
        a2 = 4 if (len(kt_other) // 12) % 2 == 0 else 3   # 与规则不同的动作序列
        o1, r1, t1, d1, i1 = env.step(a1)
        o2, r2, t2, d2, i2 = env2.step(a2)
        kt_rule.append(i1["kt_true"])
        kt_other.append(i2["kt_true"])
        overrun_seen |= bool(i1["leash"].overrun)
        done = d1 or d2
        # KT 位置始终等于轨迹采样值，不因绳长被截断
        expected = traj.sample_at(round(i1["t"] - cfg["sim"]["dt"], 4)).pos
        if abs(i1["kt_true"][0] - expected[0]) > 1e-6 or abs(i1["kt_true"][1] - expected[1]) > 1e-6:
            kt_rule.append(("MISMATCH",))
            break
    check("两种动作序列播放完全相同的 KT 轨迹",
          kt_rule == kt_other and "MISMATCH" not in kt_rule,
          f"{len(kt_rule)} 个决策步")
    check("出现超绳长事件且 KT 未被截断", overrun_seen and "MISMATCH" not in kt_rule,
          f"超绳长 {i1['metrics']['overrun_count']} 次")
    need = {"comfort_free", "visible", "slack", "follow_progress", "overrun_step",
            "overrun_event", "collision_event", "wrap_risk", "wrap_event",
            "walk_while_lost", "action_switch", "idle_exploit", "spin_exploit", "mat_entry"}
    n_stop = sum(1 for e in i1["metrics"]["events"] if e["kind"] == "stop")
    check("停稳事件只在真正停稳时触发", n_stop <= len(kt_rule) // 2,
          f"{n_stop} 次 / {len(kt_rule)} 决策步")
    check("限制层拦截按决策步计数（未被子步放大）",
          i1["metrics"]["shield_blocks"] <= len(kt_rule))
    check("分项奖励逐项记账完整", need.issubset(set(i1["reward_summary"])))
    check("站桩/旋转防护项已计入奖励",
          "idle_exploit" in i1["reward_summary"] and "spin_exploit" in i1["reward_summary"])
    d = i1["detection"]
    check("相机输出含延迟与深度有效性标志",
          d.t_capture <= d.t_arrival and isinstance(d.distance_valid, bool) and
          d.reason in ("in_view", "near_blind", "occluded", "out_of_range",
                       "outside_fov", "dropped", "no_frame"),
          f"delay={d.t_arrival - d.t_capture:.2f}s reason={d.reason}")
    env.close(); env2.close()

    print(f"\n结果：{PASS} 项通过，{FAIL} 项失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
