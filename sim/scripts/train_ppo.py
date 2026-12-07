"""交付二：CPU 上的短 PPO 训练（关闭渲染）。

    .venv/Scripts/python.exe sim/scripts/train_ppo.py
    .venv/Scripts/python.exe sim/scripts/train_ppo.py --timesteps 20000 --tag smoke

产出：权重 .zip、完整配置、种子、启动命令 reproduce.sh、逐回合指标 JSONL
与训练曲线 PNG，全部落在 sim/artifacts/checkpoints/。
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.utils import set_random_seed  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from g1_kt_sim import ensure_trajectories, load_config  # noqa: E402
from g1_kt_sim.config import save_config  # noqa: E402
from g1_kt_sim.env import G1KTEnv  # noqa: E402

CKPT_DIR = ROOT / "artifacts" / "checkpoints"


class RandomTrajectoryWrapper(gym.Wrapper):
    """每个回合从训练轨迹集里换一条；留出轨迹绝不进入训练。"""

    def __init__(self, env: gym.Env, trajectories: list, seed: int):
        super().__init__(env)
        self.trajectories = trajectories
        self.rng = np.random.default_rng(int(seed))
        self.base_seed = int(seed)
        self.first_reset = True
        self.last_name = ""

    def reset(self, *, seed=None, options=None):
        # 首次 reset 给环境一个固定种子，之后由环境内部 rng 连续推进
        if self.first_reset:
            seed = self.base_seed + 1
            self.first_reset = False
        traj = self.trajectories[int(self.rng.integers(0, len(self.trajectories)))]
        self.last_name = traj.name
        opts = dict(options or {})
        opts["trajectory"] = traj
        return self.env.reset(seed=seed, options=opts)


class MetricsCallback(BaseCallback):
    """逐回合记录精简指标，用于训练曲线与可复现审计。"""

    def __init__(self, log_path: Path):
        super().__init__(verbose=0)
        self.log_path = log_path
        self.records: list[dict] = []

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            m = info.get("metrics", {})
            self.records.append({
                "timestep": int(self.num_timesteps),
                "trajectory": info.get("trajectory", ""),
                "total_reward": m.get("total_reward"),
                "visible_ratio": m.get("visible_ratio"),
                "overrun_count": m.get("overrun_count"),
                "overrun_time": m.get("overrun_time"),
                "collision_count": m.get("collision_count"),
                "wrap_count": m.get("wrap_count"),
                "idle_move_time_in_comfort": m.get("idle_move_time_in_comfort"),
                "standstill_ratio": m.get("standstill_ratio"),
                "spin_ratio": m.get("spin_ratio"),
                "shield_blocks": m.get("shield_blocks"),
            })
        return True

    def _on_training_end(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_env(cfg: dict, train_trajs: list, rank: int, seed: int):
    def _init():
        env = G1KTEnv(cfg, train_trajs[rank % len(train_trajs)],
                      render_mode=None, randomize=True,
                      policy_label=f"PPO-train-{rank}")
        env = RandomTrajectoryWrapper(env, train_trajs, seed + rank * 7919)
        return Monitor(env)
    return _init


def plot_curve(records: list[dict], path: Path) -> None:
    if not records:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r["timestep"] for r in records]
        ys = [r["total_reward"] or 0.0 for r in records]
        vis = [r["visible_ratio"] or 0.0 for r in records]
        # 滑动平均
        def smooth(v, k=15):
            return [float(np.mean(v[max(0, i - k + 1):i + 1])) for i in range(len(v))]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        ax[0].plot(xs, ys, alpha=0.25, linewidth=0.8, color="#4a9eff")
        ax[0].plot(xs, smooth(ys), linewidth=2, color="#1257b8")
        ax[0].set_title("Episode reward (15-episode mean)")
        ax[0].set_xlabel("timesteps"); ax[0].grid(alpha=0.3)
        ax[1].plot(xs, vis, alpha=0.25, linewidth=0.8, color="#48c78e")
        ax[1].plot(xs, smooth(vis), linewidth=2, color="#17805a")
        ax[1].set_title("Visible-time ratio"); ax[1].set_ylim(0, 1)
        ax[1].set_xlabel("timesteps"); ax[1].grid(alpha=0.3)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
    except Exception as e:  # 画图失败不影响训练产物
        print(f"[warn] 训练曲线绘制跳过：{e}")


def main() -> int:
    ap = argparse.ArgumentParser(description="PPO 训练（CPU / 无渲染）")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default="final", help="产物文件名标签")
    ap.add_argument("--n-envs", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    tcfg = cfg["training"]
    total_steps = int(args.timesteps or tcfg["total_timesteps"])
    seed = int(args.seed if args.seed is not None else tcfg["seed"])
    n_envs = int(args.n_envs or tcfg["n_envs"])
    set_random_seed(seed)

    trajs = ensure_trajectories(cfg)
    train_trajs = [t for t in trajs.values() if t.split == "train"]
    holdout = [t.name for t in trajs.values() if t.split == "holdout"]
    if not train_trajs:
        print("缺少训练轨迹，请先运行 generate_trajectories.py")
        return 2

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = CKPT_DIR / f"ppo_{args.tag}.zip"
    log_path = CKPT_DIR / f"train_log_{args.tag}.jsonl"
    cfg_path = CKPT_DIR / f"config_{args.tag}.json"
    manifest_path = CKPT_DIR / f"manifest_{args.tag}.json"
    curve_path = CKPT_DIR / f"train_curve_{args.tag}.png"
    reproduce_path = CKPT_DIR / f"reproduce_{args.tag}.sh"

    vec = DummyVecEnv([make_env(cfg, train_trajs, i, seed) for i in range(n_envs)])
    cb = MetricsCallback(log_path)

    model = PPO(
        "MlpPolicy", vec, verbose=1, device="cpu", seed=seed,
        learning_rate=float(tcfg["learning_rate"]),
        n_steps=int(tcfg["n_steps"]), batch_size=int(tcfg["batch_size"]),
        gamma=float(tcfg["gamma"]), n_epochs=10, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.ReLU),
    )
    print(f"[PPO] timesteps={total_steps} n_envs={n_envs} seed={seed} "
          f"train_trajs={len(train_trajs)} holdout={holdout} render=OFF device=cpu")
    t0 = time.time()
    model.learn(total_timesteps=total_steps, callback=cb, progress_bar=False)
    elapsed = time.time() - t0
    model.save(str(model_path))
    vec.close()

    save_config(cfg, cfg_path)
    command = (f".venv/Scripts/python.exe sim/scripts/train_ppo.py "
               f"--timesteps {total_steps} --seed {seed} --tag {args.tag} --n-envs {n_envs}")
    reproduce_path.write_text(
        "#!/usr/bin/env bash\n"
        "# 在仓库根目录执行；Python 3.12 + sim/requirements.txt\n"
        "set -e\n" + command + "\n", encoding="utf-8")

    manifest = {
        "model": model_path.name,
        "config": cfg_path.name,
        "train_log": log_path.name,
        "command": command,
        "seed": seed,
        "total_timesteps": total_steps,
        "n_envs": n_envs,
        "n_steps": int(tcfg["n_steps"]),
        "batch_size": int(tcfg["batch_size"]),
        "learning_rate": float(tcfg["learning_rate"]),
        "gamma": float(tcfg["gamma"]),
        "policy": "MlpPolicy net_arch=[64,64] ReLU",
        "observation_dim": 25,
        "action_space": "Discrete(5): WAIT/TURN_LEFT/TURN_RIGHT/FORWARD_LOW/STOP",
        "decision_period_s": cfg["sim"]["decision_period"],
        "sim_dt_s": cfg["sim"]["dt"],
        "episode_seconds": cfg["sim"]["episode_seconds"],
        "train_trajectories": [t.name for t in train_trajs],
        "holdout_trajectories": holdout,
        "domain_randomization": cfg["randomization"]["ranges"],
        "training_seconds": round(elapsed, 2),
        "episodes_logged": len(cb.records),
        "versions": {
            "python": platform.python_version(),
            "gymnasium": gym.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_curve(cb.records, curve_path)
    rewards = [r["total_reward"] or 0.0 for r in cb.records]
    print("[产物]")
    for p in (model_path, cfg_path, manifest_path, log_path, curve_path, reproduce_path):
        if p.exists():
            print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size / 1024:.1f} KB)")
    if rewards:
        print(f"[训练实测] episodes={len(rewards)} 用时={elapsed:.1f}s "
              f"reward 首10均值={np.mean(rewards[:10]):.2f} "
              f"末10均值={np.mean(rewards[-10:]):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
