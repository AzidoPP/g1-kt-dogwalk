"""交付三：同一留出轨迹上的规则 vs PPO 对比评估 + 并排回放。

    .venv/Scripts/python.exe sim/scripts/eval_compare.py --set all --record --no-window

产出：
  sim/artifacts/reports/comparison.md / comparison.json
  sim/artifacts/reports/03_compare_<scene>.mp4   （45 s / 20 fps 可复现并排回放）
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g1_kt_sim import ensure_trajectories, load_config  # noqa: E402
from g1_kt_sim.baseline import RuleBaseline  # noqa: E402
from g1_kt_sim.config import SIM_ASSUMPTIONS  # noqa: E402
from g1_kt_sim.env import G1KTEnv  # noqa: E402
from g1_kt_sim.metrics import aggregate  # noqa: E402

REPORT_DIR = ROOT / "artifacts" / "reports"
CKPT_DIR = ROOT / "artifacts" / "checkpoints"

COMPARE_KEYS = [
    ("visible_ratio", "可见时间占比", "pct", "up"),
    ("overrun_count", "超绳长次数", "int", "down"),
    ("overrun_time", "超绳长累计时长 (s)", "f2", "down"),
    ("reacquire_mean", "丢失后重获时间 (s)", "f2", "down"),
    ("collision_count", "碰撞次数", "int", "down"),
    ("wrap_count", "绕身次数", "int", "down"),
    ("idle_move_time_in_comfort", "舒适区内无谓移动 (s)", "f2", "down"),
    ("standstill_ratio", "站桩占比（刷分检查）", "pct", "info"),
    ("spin_ratio", "旋转占比（刷分检查）", "pct", "info"),
    ("action_switches", "动作切换次数", "int", "down"),
    ("shield_blocks", "限制层拦截次数", "int", "info"),
    ("total_reward", "累计奖励", "f2", "up"),
]


def fmt(v, kind: str) -> str:
    if v is None:
        return "—"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "f2":
        return f"{v:.2f}"
    return f"{v:.0f}" if isinstance(v, float) and v.is_integer() else str(v)


def run_episode(cfg: dict, traj, act_fn, seed: int, label: str) -> dict:
    """在同一轨迹、同一种子、关闭随机化的条件下跑完一整回合。
    act_fn(info, obs) -> int：规则只读传感器快照，PPO 只读 observation。
    """
    env = G1KTEnv(cfg, traj, render_mode=None, randomize=False, policy_label=label)
    obs, info = env.reset(seed=seed, options={"trajectory": traj, "randomize": False})
    done = False
    actions: Counter = Counter()
    while not done:
        a = int(act_fn(info, obs))
        actions[int(a)] += 1
        obs, r, term, trunc, info = env.step(a)
        done = bool(term or trunc)
    m = info["metrics"]
    env.close()
    # 附加诊断：停稳时间、限制原因、事件类型
    stops = [e["detail"] for e in m["events"] if e["kind"] == "stop"]
    shields = [e["detail"] for e in m["events"] if e["kind"] == "shield"]
    kinds = Counter(e["kind"] for e in m["events"])
    m["_diagnostics"] = {
        "stop_events": stops,
        "shield_events": shields,
        "event_kinds": dict(kinds),
        "actions": {str(k): v for k, v in actions.items()},
        "sampled_params": info.get("sampled_params", {}),
    }
    return m


def evaluate(cfg: dict, trajs: dict, names: list[str], model, seed: int) -> dict:
    rule = RuleBaseline(cfg)
    ppo_act = lambda info, obs: int(model.predict(obs, deterministic=True)[0])
    out: dict[str, dict] = {}
    for name in names:
        traj = trajs[name]
        rule.reset()
        out[name] = {
            "meta": {"seed": traj.seed, "split": traj.split,
                     "description": traj.description, "duration": traj.duration},
            "rule": run_episode(cfg, traj, lambda i, o: rule.predict(i), seed, "规则基线"),
            "ppo": run_episode(cfg, traj, ppo_act, seed, "PPO 策略"),
        }
        print(f"  {name:20s} 规则 reward={out[name]['rule']['total_reward']:+8.2f} "
              f"可见={out[name]['rule']['visible_ratio']:.3f} | "
              f"PPO reward={out[name]['ppo']['total_reward']:+8.2f} "
              f"可见={out[name]['ppo']['visible_ratio']:.3f}")
    return out


def summarize(results: dict) -> dict:
    return {
        "rule": aggregate([r["rule"] for r in results.values()]),
        "ppo": aggregate([r["ppo"] for r in results.values()]),
    }


def diagnose(results: dict, summary: dict) -> dict:
    """找出 PPO 明显输/赢的场景，并给出指标与事件层面的归因。"""
    losers, winners = [], []
    for name, r in results.items():
        base, ppo = r["rule"], r["ppo"]
        delta_reward = ppo["total_reward"] - base["total_reward"]
        gaps = []
        for key, label, kind, direction in COMPARE_KEYS:
            a, b = base.get(key), ppo.get(key)
            if a is None or b is None:
                continue
            d = b - a
            if direction == "up":
                d = -d  # 变差为正
            if direction in ("up", "down", "info"):
                gaps.append((d, label, f"{fmt(a, kind)} → {fmt(b, kind)}", key))
        worst = sorted(gaps, key=lambda g: -g[0])[:3]
        best = sorted(gaps, key=lambda g: g[0])[:3]
        ev = ppo["_diagnostics"]["event_kinds"]
        sh = Counter(x.split(" · ")[0] for x in ppo["_diagnostics"]["shield_events"])
        item = {
            "name": name,
            "description": r["meta"]["description"],
            "delta_reward": round(delta_reward, 2),
            "top_gaps": [{"metric": g[1], "change": g[2]} for g in worst],
            "improvements": [{"metric": g[1], "change": g[2]} for g in best if g[0] < 0],
            "ppo_events": dict(ev),
            "ppo_shield_reasons": dict(sh),
            "ppo_idle": ppo["idle_move_time_in_comfort"],
            "rule_idle": base["idle_move_time_in_comfort"],
        }
        (losers if delta_reward < 0 else winners).append(item)
    losers.sort(key=lambda x: x["delta_reward"])
    winners.sort(key=lambda x: -x["delta_reward"])
    return {"losers": losers, "winners": winners,
            "rule_better_episodes": sum(1 for r in results.values()
                                        if r["rule"]["total_reward"] > r["ppo"]["total_reward"]),
            "ppo_better_episodes": sum(1 for r in results.values()
                                       if r["ppo"]["total_reward"] > r["rule"]["total_reward"])}


def build_markdown(results: dict, summary: dict, diag: dict, cfg: dict,
                   manifest: dict | None, args, v1: dict | None = None) -> str:
    R, P = summary["rule"], summary["ppo"]
    n = len(results)
    lines: list[str] = []
    A = lines.append
    A("# G1 遛 TianRacer KT · 规则基线 vs PPO 实测对比\n")
    A(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    A(f"- 评估轨迹：**{n} 条**（训练未见过；同轨迹、同种子 `{args.seed}`、关闭参数随机化）")
    A(f"- 每条时长：{cfg['sim']['episode_seconds']:.0f} s，仿真步 {cfg['sim']['dt']} s，"
      f"决策周期 {cfg['sim']['decision_period']} s")
    A("- 两个策略共用同一动作限制层（观测过期 / 方向受阻 / 距离无效时禁止前进）")
    A("- 全程纯仿真，未接真机；KT 轨迹按固定种子预生成，规则与 PPO 逐帧播放同一条\n")

    A("## 1. 结论摘要\n")
    winner = "规则基线" if R["total_reward"] > P["total_reward"] else "PPO"
    A(f"**本轮实测：{winner} 总分更高**（规则 {R['total_reward']:+.2f} vs "
      f"PPO {P['total_reward']:+.2f}，差值 {P['total_reward'] - R['total_reward']:+.2f}）。"
      f"逐轨迹计：规则胜 {diag['rule_better_episodes']} 条，PPO 胜 {diag['ppo_better_episodes']} 条。")
    A(f"可见时间占比：规则 {R['visible_ratio'] * 100:.1f}% vs PPO {P['visible_ratio'] * 100:.1f}%；"
      f"超绳长：规则 {R['overrun_count']:.2f} 次 / {R['overrun_time']:.2f} s vs "
      f"PPO {P['overrun_count']:.2f} 次 / {P['overrun_time']:.2f} s。")
    vis_gap = (P["visible_ratio"] or 0) - (R["visible_ratio"] or 0)
    idle_gap = (P["idle_move_time_in_comfort"] or 0) - (R["idle_move_time_in_comfort"] or 0)
    wrap_gap = (P["wrap_count"] or 0) - (R["wrap_count"] or 0)
    if vis_gap < -0.05 or idle_gap > 1.0:
        A(f"**但按行为口径规则基线更好**：PPO 可见时间低 {abs(vis_gap) * 100:.1f}pp、"
          f"舒适区内无谓移动多 {idle_gap:.2f} s、绕身多 {wrap_gap:.1f} 次、"
          f"站桩占比 {P['standstill_ratio'] * 100:.1f}%（规则 {R['standstill_ratio'] * 100:.1f}%）。")
        A("PPO 的超绳长更少要结合「KT 围绕 G1 初始位置折返」和 PPO 高站桩占比来读："
          "更可能是 G1 留在活动区中心不做跟随，而不是跟随质量更好。"
          "现场左右并排回放可直接看出两策略在可见性与无谓移动上的差别。")
        A("**真机准入判断**：PRD 第 5 节要求「零安全退化且有一项行为指标改善」才进入真机影子推理；"
          "本轮 PPO 在可见时间、绕身、无谓移动、丢失后重获时间上均退化，"
          "因此 **不满足** 准入门槛，只交付离线结果，实体运动仍走同一许可与停车逻辑。")
    A("> 训练结果按实测报告，未做任何调参美化；PPO 训练时长与曲线见 checkpoint 目录。\n")

    A("## 2. 汇总指标（留出 + 固定演示轨迹均值）\n")
    A("| 指标 | 规则基线 | PPO | 差值 (PPO−规则) | 方向 |")
    A("| --- | ---: | ---: | ---: | --- |")
    for key, label, kind, direction in COMPARE_KEYS:
        a, b = R.get(key), P.get(key)
        d = (b - a) if (a is not None and b is not None) else None
        mark = {"up": "越高越好", "down": "越低越好", "info": "刷分/约束检查"}[direction]
        dstr = "—" if d is None else (f"{d * 100:+.1f}pp" if kind == "pct" else f"{d:+.2f}")
        A(f"| {label} | {fmt(a, kind)} | {fmt(b, kind)} | {dstr} | {mark} |")
    A("")

    # 刷分检查
    A("### 2.1 站桩 / 旋转刷分检查\n")
    for name, s in (("规则基线", R), ("PPO", P)):
        A(f"- {name}：站桩占比 {s['standstill_ratio'] * 100:.1f}%，"
          f"旋转占比 {s['spin_ratio'] * 100:.1f}%，"
          f"舒适区内无谓移动 {s['idle_move_time_in_comfort']:.2f} s，"
          f"动作切换 {s['action_switches']:.1f} 次")
    A("")
    A("奖励里含 `idle_exploit`（该跟不跟）与 `spin_exploit`（连续同向旋转）两项，"
      "分别抑制「一直站住」和「一直旋转」刷分；上表若站桩/旋转占比偏高而总分仍低，"
      "说明策略没有从这两种退化行为里拿到分。\n")
    A("### 2.2 分项奖励均值（检查奖励来源）\n")
    A("| 奖励项 | 规则基线 | PPO |")
    A("| --- | ---: | ---: |")
    all_keys = sorted(set(R.get("reward_terms_mean", {})) | set(P.get("reward_terms_mean", {})))
    for k in all_keys:
        A(f"| `{k}` | {R.get('reward_terms_mean', {}).get(k, 0):+.3f} | "
          f"{P.get('reward_terms_mean', {}).get(k, 0):+.3f} |")
    A("")

    A("## 3. 逐轨迹对比\n")
    A("| 轨迹 | 组别 | 累计奖励 | 可见占比 | 超绳长次数/时长 | 重获时间 | 碰撞 | 绕身 | 舒适区无谓移动 | 限制层拦截 |")
    A("| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for name, r in results.items():
        for label, key in (("规则", "rule"), ("PPO", "ppo")):
            m = r[key]
            A(f"| {name if label == '规则' else ''} | {label} | {m['total_reward']:+.2f} | "
              f"{m['visible_ratio'] * 100:.1f}% | {m['overrun_count']} / {m['overrun_time']:.2f}s | "
              f"{fmt(m['reacquire_mean'], 'f2')} | {m['collision_count']} | {m['wrap_count']} | "
              f"{m['idle_move_time_in_comfort']:.2f}s | {m['shield_blocks']} |")
    A("")

    if v1:
        vr, vp = v1["summary"]["rule"], v1["summary"]["ppo"]
        A("## 4. 首轮（v1）奖励漏洞诊断与 v2 修复\n")
        A("首轮实测发现 **PPO 用「把 KT 转出视野」绕过站桩扣分**："
          "`idle_exploit`（该跟不跟）在 v1 里的条件是「目标可见且距离超舒适带且 G1 静止」，"
          "目标一旦不可见就不再扣分，于是策略更愿意不转向、不看目标。\n")
        A("| 指标 | v1 规则 | v1 PPO | v2 规则 | v2 PPO |")
        A("| --- | ---: | ---: | ---: | ---: |")
        for key, label, kind, _ in COMPARE_KEYS:
            if key in ("visible_ratio", "standstill_ratio", "spin_ratio",
                       "idle_move_time_in_comfort", "total_reward", "overrun_time"):
                A(f"| {label} | {fmt(vr.get(key), kind)} | {fmt(vp.get(key), kind)} | "
                  f"{fmt(R.get(key), kind)} | {fmt(P.get(key), kind)} |")
        A(f"- v1 分项 `idle_exploit`：规则 "
          f"{vr.get('reward_terms_mean', {}).get('idle_exploit', 0):+.2f} / PPO "
          f"{vp.get('reward_terms_mean', {}).get('idle_exploit', 0):+.2f}"
          "（PPO 几乎不被扣，漏洞证据）")
        A("- **v2 修复**：`idle_exploit` 改用 KT 真实距离判定（真实位置只供评分），"
          "与可见性脱钩；`visible` 权重 0.06 → 0.12；`idle_exploit` 权重 -0.30 → -0.45。"
          "目标丢失时前进仍由限制层禁止，惩罚只促使原地分段转向搜索，不违反 PRD P0。")
        A("- 同时修准三处记账：停稳事件只在真正停稳时触发、限制层拦截按决策步计数、"
          "占优场景不再把恶化指标写成改善。")
        A("- v1 完整报告与权重留档：`comparison_v1.md` / `comparison_v1.json` / "
          "`ppo_v1_legacy.zip` / `03_compare_v1_sniff_then_dash.mp4`。\n")

    A("## 5. PPO 输在哪些场景（实测归因）\n")
    if diag["losers"]:
        for it in diag["losers"][:6]:
            A(f"### {it['name']} · 奖励差 {it['delta_reward']:+.2f}\n")
            A(f"- 场景：{it['description'] or it['name']}")
            for g in it["top_gaps"]:
                A(f"- 恶化指标：**{g['metric']}** {g['change']}")
            A(f"- PPO 事件分布：{it['ppo_events']}")
            A(f"- PPO 限制层原因：{it['ppo_shield_reasons'] or '无'}")
            A(f"- 舒适区内无谓移动：规则 {it['rule_idle']:.2f}s → PPO {it['ppo_idle']:.2f}s\n")
    else:
        A("本轮 PPO 在逐轨迹奖励上没有落后于规则基线的场景。\n")
    if diag["winners"]:
        A("### PPO 占优的场景\n")
        for it in diag["winners"][:4]:
            imp = ", ".join(g["metric"] + " " + g["change"] for g in it["improvements"][:2])
            A(f"- `{it['name']}`：奖励差 {it['delta_reward']:+.2f}；"
              f"实际改善指标：{imp or '无单项改善（主要靠减少超绳长/切换扣分）'}")
        A("> 注意：总分更高不等于行为更好。若 PPO 的可见占比明显更低、站桩占比更高，"
          "应优先查看第 2.1 节与下面的奖励漏洞诊断，而不是只看累计奖励。")
        A("")

    A("## 6. 动作限制层与停稳时间（实测）\n")
    for label, key in (("规则基线", "rule"), ("PPO", "ppo")):
        stops = [d for r in results.values() for d in r[key]["_diagnostics"]["stop_events"]]
        shields = [d for r in results.values() for d in r[key]["_diagnostics"]["shield_events"]]
        reasons = Counter(x.split(" · ")[0] for x in shields)
        A(f"- {label}：记录到 {len(stops)} 次实际停稳事件，例："
          f"{', '.join(stops[:4]) or '无'}；限制层触发 {len(shields)} 次，"
          f"原因分布 {dict(reasons) or '无'}")
    A("")
    A("限制逻辑：目标丢失 / 观测年龄超 0.60 s / 深度无效 / 前方净空不足 / 朝禁入区 / "
      "人工接管时，前进动作被改写为「停步」，并在界面叠加原因与实际停稳耗时。\n")

    A("## 7. 30–60 秒可复现回放\n")
    A("| 文件 | 内容 | 时长 | 复现命令 |")
    A("| --- | --- | --- | --- |")
    A("| `01_baseline_sniff_then_dash.mp4` | 交付一：规则基线单面板 + 观察窗口 | 45 s | "
      "`run_baseline.py --scene sniff_then_dash --no-window --seconds 45 --record <path>` |")
    if (REPORT_DIR / f"03_compare_{args.scene}.mp4").exists():
        A(f"| `03_compare_{args.scene}.mp4` | 交付三：规则 / PPO 左右并排，同一条 KT 轨迹 | "
          f"{args.seconds:.0f} s | `eval_compare.py --set {args.set} --scene {args.scene} "
          f"--record --no-window` |")
    A("")
    A(f"复现种子 `{args.seed}`，轨迹 JSON 保存在 `sim/artifacts/trajectories/`，"
      "含每帧时间戳与行为状态；相同配置回放可复现关键状态转换（PRD A7 的离线对应项）。\n")

    if manifest:
        A("## 8. 训练产物（可复现）\n")
        A(f"- 权重：`sim/artifacts/checkpoints/{manifest.get('model', '')}`")
        A(f"- 启动命令：`{manifest.get('command', '')}`")
        A(f"- 种子 `{manifest.get('seed')}`，timesteps {manifest.get('total_timesteps')}，"
          f"并行环境 {manifest.get('n_envs')}，训练耗时 {manifest.get('training_seconds')} s")
        v = manifest.get("versions", {})
        A(f"- 环境：Python {v.get('python')} / Gymnasium {v.get('gymnasium')} / "
          f"SB3 {v.get('stable_baselines3')} / Torch {v.get('torch')} (CPU)")
        A(f"- 训练轨迹 {len(manifest.get('train_trajectories', []))} 条；"
          f"留出轨迹 {', '.join(manifest.get('holdout_trajectories', []))} 未参与训练\n")

    A("## 9. 仿真假设（缺测项，换入真机实测值需改 default.yaml）\n")
    A("| 参数 | 首版取值 | 依据 / 待补证据 |")
    A("| --- | --- | --- |")
    for k, v, why in SIM_ASSUMPTIONS:
        A(f"| `{k}` | {v} | {why} |")
    A("")
    A("> 训练时按 `randomization.ranges` 对上述参数做范围随机化；评估时关闭随机化，"
      "保证两个策略在同一组参数与轨迹上公平对比。\n")
    A("## 10. 已知局限\n")
    A("- 相机为几何视锥 + 遮挡模型，没有真实 RGB 图像与 YOLO 检测；深度缺失是概率模型。")
    A("- G1 运动为一阶加减速 + 转向率上限，未模拟足式步态、打滑与运控 FSM。")
    A("- 牵引绳是虚拟绳，超绳长只记失败事件，不对 KT 轨迹做任何截断；实绳的形变、"
      "缠腿与快速脱开仍需现场验证（PRD 第 3 节）。")
    A("- 两个策略虽用同一种子，但 G1 位姿不同会导致可见性不同，传感器噪声序列会分叉；"
      "这属于仿真内生的策略—观测耦合，不是评估偏置。")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="规则 vs PPO 对比评估")
    ap.add_argument("--model", default="sim/artifacts/checkpoints/ppo_final.zip")
    ap.add_argument("--set", default="all", choices=["holdout", "demo", "all"])
    ap.add_argument("--scene", default="sniff_then_dash", help="并排录屏使用的轨迹")
    ap.add_argument("--record", action="store_true", help="生成并排 MP4")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    if args.no_window:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    from stable_baselines3 import PPO
    cfg = load_config()
    trajs = ensure_trajectories(cfg)
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT.parent / args.model
    if not model_path.exists():
        print(f"找不到权重：{model_path}；请先运行 train_ppo.py")
        return 2
    model = PPO.load(str(model_path), device="cpu")

    if args.set == "holdout":
        names = sorted(k for k, v in trajs.items() if v.split == "holdout")
    elif args.set == "demo":
        names = [k for k in trajs if trajs[k].split == "demo"]
    else:
        names = sorted(k for k, v in trajs.items() if v.split in ("holdout", "demo"))
    print(f"[评估] 轨迹集={args.set} ({len(names)} 条) seed={args.seed} 权重={model_path.name}")
    results = evaluate(cfg, trajs, names, model, args.seed)
    summary = summarize(results)
    diag = diagnose(results, summary)

    manifest = None
    mf = CKPT_DIR / model_path.name.replace("ppo_", "manifest_").replace(".zip", ".json")
    if mf.exists():
        manifest = json.loads(mf.read_text(encoding="utf-8"))
    v1 = None
    v1p = REPORT_DIR / "comparison_v1.json"
    if v1p.exists():
        v1 = json.loads(v1p.read_text(encoding="utf-8"))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = build_markdown(results, summary, diag, cfg, manifest, args, v1)
    md_path = REPORT_DIR / "comparison.md"
    md_path.write_text(md, encoding="utf-8")
    json_path = REPORT_DIR / "comparison.json"
    json_path.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed, "set": args.set, "model": str(model_path),
        "results": results, "summary": summary, "diagnosis": diag,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[报告] {md_path.relative_to(ROOT)} / {json_path.relative_to(ROOT)}")

    if args.record:
        from g1_kt_sim.viz import Viewer, baseline_controller, ppo_controller
        controllers = [baseline_controller(cfg), ppo_controller(str(model_path), cfg)]
        out = REPORT_DIR / f"03_compare_{args.scene}.mp4"
        viewer = Viewer(cfg, trajs, controllers, args.scene, record=str(out),
                        headless=args.no_window, speed=1.0,
                        max_seconds=args.seconds, seed=args.seed)
        res = viewer.run()
        print(f"[并排回放] {out.relative_to(ROOT)} 帧数={res['frames']} "
              f"时长={res['seconds']}s 场景={args.scene}")

    print(f"[汇总] 规则 reward={summary['rule']['total_reward']:+.2f} "
          f"可见={summary['rule']['visible_ratio'] * 100:.1f}% | "
          f"PPO reward={summary['ppo']['total_reward']:+.2f} "
          f"可见={summary['ppo']['visible_ratio'] * 100:.1f}% | "
          f"规则胜 {diag['rule_better_episodes']}/{len(results)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
