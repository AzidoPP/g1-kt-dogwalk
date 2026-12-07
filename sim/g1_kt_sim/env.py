"""Gymnasium 环境：G1 遛 TianRacer KT 的纯二维仿真。

时间尺度：仿真步 0.05 s，策略每 0.20 s 决策一次（frame_skip=4）。
策略只能看到 Camera 输出的模拟传感器数据；KT 真实位置、行为状态、
未来轨迹只出现在 info 里，供仿真、评分与可视化使用。
"""
from __future__ import annotations

import copy
import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .action_shield import ActionShield, ShieldContext
from .camera import Camera, Detection
from .config import randomize_config
from .g1_dynamics import (ACTION_FORWARD_LOW, ACTION_NAMES, ACTION_STOP, G1Dynamics,
                          G1State, command_for)
from .geometry import Field, wrap_angle
from .kt_behavior import KTTrajectory
from .leash import LeashModel, LeashState
from .metrics import EpisodeMetrics, MetricSample
from .rewards import RewardContext, RewardShaper


class G1KTEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, cfg: dict, trajectory: KTTrajectory,
                 render_mode: str | None = None, randomize: bool | None = None,
                 policy_label: str = "policy", takeover: bool = False):
        super().__init__()
        self.base_cfg = cfg
        self.field = Field(cfg)
        self.trajectory = trajectory
        self.render_mode = render_mode
        self.randomize = randomize
        self.policy_label = policy_label
        self.takeover = bool(takeover)

        self.dt = float(cfg["sim"]["dt"])
        self.frame_skip = max(1, int(round(float(cfg["sim"]["decision_period"]) / self.dt)))
        self.decision_dt = self.frame_skip * self.dt
        self.episode_seconds = float(cfg["sim"]["episode_seconds"])
        hist = int(cfg["camera"]["history_len"])
        self.obs_dim = 9 + 4 * hist
        self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                            shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(5)

        self.cfg = cfg
        self.t = 0.0
        self.n_decisions = 0
        self.g1 = G1State(0, 0, 0)
        self.dynamics: G1Dynamics | None = None
        self.camera: Camera | None = None
        self.leash: LeashModel | None = None
        self.shield: ActionShield | None = None
        self.rewards: RewardShaper | None = None
        self.metrics: EpisodeMetrics | None = None
        self.last_info: dict = {}
        self._renderer = None
        self._display = None

        # 决策级状态
        self.prev_action = 0
        self.prev_distance = 0.0
        self.prev_collision: str | None = None
        self.spin_count = 0
        self.last_turn_action = 0
        self._last_shield_reason = "—"
        self._cfg_sampled: dict = {}

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        opts = options or {}
        if "trajectory" in opts:
            self.trajectory = opts["trajectory"]
        if "takeover" in opts:
            self.takeover = bool(opts["takeover"])
        do_randomize = self.randomize
        if do_randomize is None:
            do_randomize = bool(self.base_cfg["randomization"]["enabled"])
        if "randomize" in opts:
            do_randomize = bool(opts["randomize"])

        self.cfg = randomize_config(self.base_cfg, rng=self.np_random, enabled=do_randomize)
        self._cfg_sampled = dict(self.cfg.get("_sampled", {}))
        self.dt = float(self.cfg["sim"]["dt"])
        self.frame_skip = max(1, int(round(float(self.cfg["sim"]["decision_period"]) / self.dt)))
        self.decision_dt = self.frame_skip * self.dt

        self.dynamics = G1Dynamics(self.cfg, self.field)
        self.camera = Camera(self.cfg, self.field, self.np_random)
        self.leash = LeashModel(self.cfg, self.field)
        self.shield = ActionShield(self.cfg)
        self.rewards = RewardShaper(self.cfg)
        self.metrics = EpisodeMetrics(self.cfg)

        self.g1 = self.dynamics.reset()
        self.t = 0.0
        self.n_decisions = 0
        self.prev_action = 0
        self.prev_collision = None
        self.spin_count = 0
        self.last_turn_action = 0
        self._last_shield_reason = "—"
        self.camera.reset(0.0)
        self.leash.reset()
        self.shield.reset()
        self.rewards.reset()
        self.metrics.reset()

        kt0 = self.trajectory.sample_at(0.0)
        self.camera.push_world_frame(0.0, self.g1.x, self.g1.y, self.g1.yaw, kt0.pos)
        det0 = self.camera.sense(0.0)
        self.camera.record_history(det0)
        clr = self.field.clearance_ahead(self.g1.pose, self.g1.yaw)
        true_b0 = wrap_angle(math.atan2(kt0.y - self.g1.y, kt0.x - self.g1.x) - self.g1.yaw)
        ls = self.leash.update(0.0, self.g1.pose, kt0.pos,
                               det0.bearing if det0.seen else 0.0, true_b0, det0.seen)
        self.prev_distance = ls.distance
        self._last_kt = kt0
        self._last_det = det0
        self._last_leash = ls
        self._last_clearance = clr

        obs = self._make_obs(det0, clr.distance)
        info = self._build_info(0.0, 0, 0, "—", False, 0.0, {}, det0, kt0, ls, clr, [])
        self.last_info = info
        return obs, info

    # ------------------------------------------------------------------ obs
    def _make_obs(self, det: Detection, clearance: float) -> np.ndarray:
        assert self.camera is not None
        half = self.camera.half_fov
        L = float(self.cfg["leash"]["length"])
        v_max = float(self.cfg["g1"]["v_max"])
        yaw_max = float(self.cfg["g1"]["yaw_rate_max"])
        age = self.camera.obs_age(self.t)
        d_norm = float(np.clip(det.distance / L, 0.0, 1.0)) if det.distance_valid else 0.0
        base = [
            1.0 if det.seen else 0.0,
            float(np.clip(det.bearing / half, -1.0, 1.0)) if det.seen else 0.0,
            d_norm,
            1.0 if det.distance_valid else 0.0,
            float(np.clip(age / 2.0, 0.0, 1.0)),
            d_norm,  # 牵引绳占比（只信有效距离）
            float(np.clip(self.g1.v / max(v_max, 1e-6), 0.0, 1.0)),
            float(np.clip(self.g1.omega / max(yaw_max, 1e-6), -1.0, 1.0)),
            float(np.clip(clearance / 2.0, 0.0, 1.0)),
        ]
        vec = np.asarray(base + self.camera.history_features(L), dtype=np.float32)
        return np.clip(vec, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ step
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.camera is not None and self.dynamics is not None
        action = int(action)
        det = self._last_det
        clr = self._last_clearance
        age = self.camera.obs_age(self.t)
        ctx = ShieldContext(
            t=self.t, seen=det.seen, obs_age=age, distance_valid=det.distance_valid,
            clearance=clr.distance, clearance_hit=clr.hit,
            kt_in_mat=self._last_leash.mat_enter, takeover=self.takeover,
        )
        dec = self.shield.apply(action, ctx)
        cmd = command_for(dec.action, self.cfg)

        # 连续同向转动作计数（旋转刷分防护）
        if dec.action in (1, 2):
            self.spin_count = self.spin_count + 1 if dec.action == self.last_turn_action else 1
            self.last_turn_action = dec.action
        else:
            self.spin_count = 0

        any_overrun_rising = False
        any_wrap_rising = False
        any_collision_rising = False
        last_ls: LeashState = self._last_leash
        last_kt = self._last_kt
        last_clr = clr
        last_settle: float | None = None
        det = self._last_det
        subframes: list[dict] = []

        for _ in range(self.frame_skip):
            t = self.t
            kt = self.trajectory.sample_at(t)
            self.camera.push_world_frame(t, self.g1.x, self.g1.y, self.g1.yaw, kt.pos)
            det = self.camera.sense(t)
            dinfo = self.dynamics.step(self.g1, cmd, self.dt)
            if dinfo["settle_time"] is not None:
                last_settle = dinfo["settle_time"]
            collision = dinfo["collision"]
            any_collision_rising |= (collision is not None and collision != self.prev_collision)
            self.prev_collision = collision

            clr = self.field.clearance_ahead(self.g1.pose, self.g1.yaw)
            dx, dy = kt.pos[0] - self.g1.x, kt.pos[1] - self.g1.y
            true_b = wrap_angle(math.atan2(dy, dx) - self.g1.yaw)
            ls = self.leash.update(t, self.g1.pose, kt.pos,
                                   det.bearing if det.seen else true_b, true_b, det.seen)
            any_overrun_rising |= ls.overrun_rising
            any_wrap_rising |= ls.wrap_rising

            self.metrics.update_substep(MetricSample(
                t=t, dt=self.dt, seen=det.seen, reliable=det.reliable, edge=det.edge,
                bearing=det.bearing, distance=ls.distance, comfort=ls.comfort,
                overrun=ls.overrun, overrun_rising=ls.overrun_rising,
                wrap_rising=ls.wrap_rising, recall=ls.recall,
                recall_rising=ls.recall_rising, kt_in_mat=ls.mat_enter,
                collision=collision, v=self.g1.v, omega=self.g1.omega,
                action=dec.action, blocked=dec.blocked, reward_terms={},
            ))
            last_ls, last_kt, last_clr = ls, kt, clr
            self.t += self.dt
            # 渲染子帧：录屏时按 20 Hz 播放，动作 / 限制原因保持本决策步不变
            subframes.append({
                "t": self.t,
                "g1": copy.copy(self.g1),
                "kt_frame": kt,
                "detection": det,
                "leash": ls,
                "clearance": clr.distance,
                "clearance_hit": clr.hit,
                "collision": collision,
            })

        camera = self.camera
        camera.record_history(det)
        stale = camera.obs_age(self.t) > float(self.cfg["shield"]["max_obs_age"])
        rctx = RewardContext(
            dt_dec=self.decision_dt, seen=det.seen, obs_age=camera.obs_age(self.t),
            comfort=last_ls.comfort, distance=last_ls.distance,
            true_distance=last_ls.distance,
            prev_distance=self.prev_distance, slack=last_ls.slack,
            leash_len=float(self.cfg["leash"]["length"]),
            overrun=last_ls.overrun, overrun_rising=any_overrun_rising,
            collision_rising=any_collision_rising, wrap_risk=last_ls.wrap_risk,
            wrap_rising=any_wrap_rising, v=self.g1.v, action=dec.action,
            prev_action=self.prev_action, spin_count=self.spin_count,
            kt_in_mat=last_ls.mat_enter, obs_stale=stale,
        )
        total_reward, terms = self.rewards.step(rctx)
        self.metrics.add_reward_terms(terms)
        if dec.blocked:
            self.metrics.shield_blocks += 1
        if dec.blocked and dec.reason_text != self._last_shield_reason:
            self.metrics._emit(self.t, "shield", dec.reason_text)
        self._last_shield_reason = dec.reason_text
        if last_settle is not None:
            self.metrics._emit(self.t, "stop", f"实际停稳 {last_settle:.2f}s")

        events = self.metrics.drain_events()
        self.prev_distance = last_ls.distance
        self.prev_action = dec.action
        self.n_decisions += 1
        self._last_det = det
        self._last_leash = last_ls
        self._last_kt = last_kt
        self._last_clearance = last_clr

        truncated = self.t >= self.episode_seconds - 1e-6
        obs = self._make_obs(det, last_clr.distance)
        info = self._build_info(self.t, action, dec.action, dec.reason_text,
                                dec.blocked, total_reward, terms, det, last_kt,
                                last_ls, last_clr, events, last_settle)
        info["subframes"] = subframes
        self.last_info = info
        return obs, float(total_reward), False, truncated, info

    # ------------------------------------------------------------------ info
    def _build_info(self, t: float, requested: int, executed: int, reason: str,
                    blocked: bool, reward: float, terms: dict, det: Detection,
                    kt, ls: LeashState, clr, events: list[dict],
                    settle: float | None = None) -> dict:
        return {
            "t": t,
            "decision_index": self.n_decisions,
            "action_requested": int(requested),
            "action_executed": int(executed),
            "action_name": ACTION_NAMES[int(executed)],
            "action_requested_name": ACTION_NAMES[int(requested)],
            "shield_reason": reason,
            "shield_blocked": bool(blocked),
            "shield_summary": self.shield.summary(),
            "detection": det,
            "visible": bool(det.seen),
            "bearing": det.bearing,
            "distance_measured": det.distance,
            "distance_valid": bool(det.distance_valid),
            "obs_age": self.camera.obs_age(t),
            "kt_true": kt.pos,
            "kt_frame": kt,
            "kt_behavior": kt.behavior,
            "kt_speed": kt.speed,
            "g1": self.g1,
            "leash": ls,
            "clearance": clr.distance,
            "clearance_hit": clr.hit,
            "reward": reward,
            "reward_terms": terms,
            "events": events,
            "settle_time": settle if settle is not None else self.g1.last_settle_time,
            "mode": self.g1.mode,
            "takeover": self.takeover,
            "trajectory": self.trajectory.name,
            "policy_label": self.policy_label,
            "metrics": self.metrics.snapshot(),
            "reward_summary": self.rewards.summary(),
            "sampled_params": dict(self._cfg_sampled),
        }

    # ------------------------------------------------------------------ misc
    def set_takeover(self, value: bool) -> None:
        """界面/脚本模拟操作员接管（PRD P0）：撤权后不得有新的自主速度。"""
        self.takeover = bool(value)

    def render(self):
        if self.render_mode is None:
            return None
        from .viz import draw_scene_surface
        surf = draw_scene_surface(self, width=760, height=620)
        if self.render_mode == "rgb_array":
            arr = pygame_surface_to_rgb(surf)
            return arr
        import pygame
        if self._display is None:
            pygame.init()
            self._display = pygame.display.set_mode((760, 620))
        self._display.blit(surf, (0, 0))
        pygame.display.flip()
        return None

    def close(self):
        if self._display is not None:
            import pygame
            pygame.display.quit()
            self._display = None


def pygame_surface_to_rgb(surf) -> np.ndarray:
    import pygame
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)
