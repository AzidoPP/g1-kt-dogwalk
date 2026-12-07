# G1 遛 TianRacer KT · 二维强化学习仿真

**PlusPlus · DDC 2026 黑客松**｜纯仿真、CPU 可运行、可录屏。对应 `docs/PRD.md` 第 5 节「RL 实验」的离线对照实验，以及 TODO H9–11「主链通过后开始二维 RL 对照实验」。

本目录全部工作都在独立分支 `dev/rl-sim` 上，**不接真机**：G1 运动、头部相机、牵引绳、KT 车手轨迹全部由仿真生成。首版目标是先交付规则基线可视化，再训练 PPO，最后在同一组留出轨迹上实测对比。

---

## 1. 交付顺序与三条主命令

| 顺序 | 交付物 | 命令 |
| --- | --- | --- |
| ① | 可视化规则基线（俯视「2D 游戏」界面 + 45 s 录屏） | `.venv/Scripts/python.exe sim/scripts/run_baseline.py --scene sniff_then_dash` |
| ② | PPO 短训练（关渲染，权重 / 配置 / 种子 / 启动命令） | `.venv/Scripts/python.exe sim/scripts/train_ppo.py` |
| ③ | 留出轨迹对比报告 + 左右并排回放 | `.venv/Scripts/python.exe sim/scripts/eval_compare.py --set all --record --no-window` |

先跑一次环境自检（含 `gymnasium.utils.env_checker.check_env`）：

~~~bash
.venv/Scripts/python.exe sim/scripts/check_env.py
.venv/Scripts/python.exe sim/tests/test_sim.py
~~~

### 环境准备（Python 3.12，CPU 即可）

~~~bash
py -3.12 -m venv .venv                      # 或任意 Python 3.12 解释器
.venv/Scripts/python.exe -m pip install -r sim/requirements.txt
~~~

已验证版本：Python 3.12.14 / Gymnasium 1.4.0 / Stable-Baselines3 2.9.2 / Torch 2.15.0+cpu / pygame-ce 2.5.8。录屏用 `imageio-ffmpeg` 自带的静态 ffmpeg，无需系统安装 ffmpeg。

---

## 2. 快速开始

~~~bash
# 生成 / 重生成全部 KT 轨迹（带时间戳 JSON）
.venv/Scripts/python.exe sim/scripts/generate_trajectories.py --force

# ① 打开规则基线可视化窗口（现场演示）
.venv/Scripts/python.exe sim/scripts/run_baseline.py --scene sniff_then_dash

# ① 无窗口录屏 45 s（服务端回放）
.venv/Scripts/python.exe sim/scripts/run_baseline.py --scene occlusion_return \
  --no-window --seconds 45 --record sim/artifacts/reports/01_baseline_occlusion.mp4

# ② 训练（约 2–3 分钟，120k timesteps，CPU）
.venv/Scripts/python.exe sim/scripts/train_ppo.py

# ③ 评估 + 并排录屏
.venv/Scripts/python.exe sim/scripts/eval_compare.py --set all --record --no-window

# 任意轨迹 / 任意策略的可复现回放
.venv/Scripts/python.exe sim/scripts/replay.py --scene mat_approach --mode compare \
  --no-window --seed 20261207 --seconds 45 \
  --record sim/artifacts/reports/replay_mat_approach.mp4
~~~

界面按键：`1–4` 切关卡、`←/→` 切场景、`空格` 暂停、`R` 重播、`T` 模拟人工接管、`S` 截图、`+/-` 调速、`ESC` 退出。

---

## 3. 目录结构

| 路径 | 内容 |
| --- | --- |
| `config/default.yaml` | 全部参数；`[假设]` 注释标出缺测项与范围随机化区间 |
| `g1_kt_sim/config.py` | 配置加载、域随机化、仿真假设清单 |
| `g1_kt_sim/geometry.py` | 8×6 m 场地、软障碍、禁入区、视线遮挡、前向净空、碰撞 |
| `g1_kt_sim/kt_behavior.py` | 带持续时间的 KT 行为状态机、带时间戳轨迹、四条演示 + 留出集 |
| `g1_kt_sim/g1_dynamics.py` | G1 位姿、起步等待、加减速、转向率上限、停车惯性、可配置侧移 |
| `g1_kt_sim/camera.py` | 69° RGB 视锥、近处盲区、障碍遮挡、观测延迟、漏检、扰动、深度有效性 |
| `g1_kt_sim/leash.py` | 虚拟绳、舒适带、超绳长失败事件、绕身风险与绕身事件 |
| `g1_kt_sim/action_shield.py` | 规则 / PPO 共用的唯一运动出口（动作限制层） |
| `g1_kt_sim/rewards.py` | 分项奖励，逐项记账 |
| `g1_kt_sim/env.py` | Gymnasium 环境（0.05 s 仿真 / 0.2 s 决策 / 25 维观测 / 5 离散动作） |
| `g1_kt_sim/baseline.py` | 带迟滞的规则基线 |
| `g1_kt_sim/metrics.py` | 评估指标累计与聚合 |
| `g1_kt_sim/viz.py` | Pygame 俯视界面、任务卡、观察窗口、MP4 录屏 |
| `scripts/` | 自检、轨迹生成、规则可视化、训练、评估、回放 |
| `tests/test_sim.py` | 27 项自检（可复现性、运动学约束、限制层、同轨迹、奖励完整性与站桩漏洞防护） |
| `artifacts/trajectories/` | 22 条轨迹 JSON + `index.json` |
| `artifacts/checkpoints/` | PPO 权重、配置、manifest、启动命令、训练曲线与逐回合日志 |
| `artifacts/reports/` | `comparison.md` / `comparison.json` / 回放 MP4 |

---

## 4. 设计说明（对照 PRD）

### 4.1 场地与 KT 行为

- 场地 8×6 m，3 个软障碍，一块 1.35×1.60 m 的禁入区地垫（含 0.45 m 召回缓冲区）。
- 世界坐标 x 向右、y 向上；机体 x 向前、y 向左、**正方位向左**，与 PRD 第 4 节一致。
- 状态机 9 种状态：`WANDER` 慢走探索、`SNIFF` 停下闻嗅、`RESUME` 自然再起步、
  `DASH` 突然加速跑远、`CROSS_L/R` 左右横穿、`ARC` 沿弧线绕向身侧、
  `OCCLUDE_RUN` 穿障碍短时遮挡后回来、`MAT_APPROACH` 靠近地垫。
  每个状态带持续时间；速度、加速度、转弯率、角加速度都有上限，位置逐帧积分连续；
  `SNIFF` 后必经 `RESUME`，用更小的加速度自然再起步。
- **轨迹在回合开始前一次性生成**，以 G1 的**固定初始位姿**为参考点计算「跑远 / 横穿 / 绕身」，
  后续 G1 真实位置不参与生成。因此规则与 PPO 播放的是同一条逐帧轨迹（PRD：KT 始终由车手驾驶）。
- 遮挡不是硬编码 flag：KT 走到软障碍背后时，由相机视线与障碍求交自然产生 `occluded`。
- 四条固定演示：`sniff_then_dash`（闻嗅后冲远）、`edge_cross`（贴边横穿）、
  `occlusion_return`（遮挡后回来）、`mat_approach`（靠近地垫）。
  另有 12 条训练轨迹与 **6 条留出轨迹（训练未见过，seed 901–906）**。
- `[假设]` 车手回归倾向：无明确目标点的状态下离出发点 >2.3 m 会把车开回来，
  形成「区内折返 → 向外跑 → 返回」节奏，避免 KT 一路漂出场地。

### 4.2 G1 运动与相机

- 平面位姿 `(x, y, yaw)`；起步等待 `startup_delay`、加/减速度上限、转向率与角加速度上限、
  停车惯性 `stop_time`、主动制动 `brake_time`，侧移参数 `lateral_ratio` 可配置但首版不启用。
- **先转向再前进**：转向过程中前进目标速度被抑制；规则策略在方位偏差大时只做原地转向。
- 相机水平视场 69°，近处盲区 0.45 m，最远 5.2 m，深度可用到 4.2 m。
  延迟用「历史世界帧」实现：到达的画面是 `obs_delay` 秒前的 G1 位姿与 KT 位置。
  随机漏检、方位/距离高斯扰动、深度缺失概率可配置；
  **无可靠深度时保留检测（seen=True）但把 `distance_valid` 置 False**，深度缺失时界面标黄。
- 视锥绘制用射线解析求交，软障碍会在画面里投出遮挡阴影。

### 4.3 虚拟绳与绕身

- 有效绳长 2.60 m、舒适距离带 0.85–1.75 m；界面用颜色与弯曲量表示松弛 → 接近拉紧。
- **超绳长只计失败事件，绝不把 KT 位置截在绳长上**（PRD 第 3 节）。
- 绕身分两层：
  - `wrap_risk` 是**策略可见**的风险信号，只用检测方位历史估计（目标逼近视场边缘 + 相对方位持续同向变化 = 可能绕背）；
  - `wrap_rising` 是**评分事件**，用 KT 真实方位判断是否真的进入机体侧后方（真实位置只供仿真与评分，不进观测）。

### 4.4 观测、动作、奖励、限制层

- 观测 **25 维**（全部归一化到 `[-1, 1]`）：可见性、相对方位、距离、距离有效性、
  距上次可靠观测时间、绳占比、自身速度/角速度、前方净空、最近 4 个决策时刻的观测历史。
  **KT 真实位置、行为状态、未来轨迹只在 `info` 里，供仿真 / 评分 / 界面使用。**
- 离散动作 5 个：`WAIT`、`TURN_LEFT`、`TURN_RIGHT`、`FORWARD_LOW`、`STOP`。
- 规则基线带迟滞：启动跟随门限 2.00 m > 恢复等待门限 1.55 m，
  中间保持上一状态；「舒适区等待 → 贴边先转向 → 跑远再跟进 → 进入舒适区保持 0.6 s 后停」。
- **共用动作限制层**：观测过期（>0.60 s）、目标丢失、距离无效、方向受阻（净空 <0.42 m）、
  朝禁入区、KT 压到地垫、人工接管时，前进动作被改写为「停步」并记录原因；
  `info["settle_time"]` 给出从发出停步到速度 `<0.03 m/s` 的**实际停稳耗时**。
- 奖励逐项记账：舒适区自由活动、保持可见、绳松弛、跟进距离（正）；
  超绳长、碰撞、绕身风险、丢失后继续行走、频繁起停、KT 进入禁入区（负）；
  另加 `idle_exploit`（该跟不跟）与 `spin_exploit`（连续同向旋转）两项，
  **专门防「一直站住」或「一直旋转」刷分**，评估表会列出两策略的站桩/旋转占比。

> **v2 奖励漏洞修复（实测驱动）**：首轮训练后评估发现 PPO 站桩 72.2%、可见率仅 41.6%，
> 而 `idle_exploit` 几乎不被扣分——因为首版该项要求「目标可见」，策略把 KT 转出视野即可绕过。
> v2 把该判定改为使用 **KT 真实距离**（真实位置只供仿真与评分，不进观测），与可见性脱钩；
> `visible` 权重 0.06→0.12、`idle_exploit` -0.30→-0.45。目标丢失时前进仍被限制层禁止，
> 惩罚只促使原地分段转向搜索，不违反 PRD P0。首轮报告/权重留档为
> `comparison_v1.md` / `ppo_v1_legacy.zip`，报告第 4 节给出 v1→v2 对照。

### 4.5 现场画面

左右并排：同一条 KT 轨迹、同一时刻。画面含 G1 朝向、带遮挡与盲区的相机视锥、
KT 连续路径尾迹、松弛/拉紧的牵引绳、软障碍、禁入区地垫、检测框与距离/方位、
事件飘字（贴边、丢失、重见、超绳长、召回、绕身、限制层、实际停稳）、
当前距离/可见性/实际动作/限制原因、四张关卡任务卡。
单策略模式右侧额外有「G1 观察窗口」，把传感器读数、决策依据、分项奖励和事件时间轴摊开，
回答 PRD 第 1 节「G1 看见的是哪辆车、它为什么现在动或等、目标丢失后它怎么处理」。

录屏 1600×920 / 20 fps / H.264，按仿真子帧渲染（策略 5 Hz，画面 20 Hz 平滑）。

---

## 5. 仿真假设（缺测项，换真机实测值只需改 `config/default.yaml`）

| 参数 | 首版取值 | 依据 / 待补证据 |
| --- | --- | --- |
| `sim.dt` / `sim.decision_period` | 0.05 s / 0.20 s | 仿真步长；端到端时延未实测 |
| `g1.startup_delay` | 0.20–0.45 s | 起步等待；PRD H9–11 待实测 |
| `g1.v_max` / `g1.stop_time` | 0.70–1.00 m/s / 0.30–0.60 s | 高层速度上限与停车惯性；空场短测待记 |
| `g1.yaw_rate_max` / `g1.lateral_ratio` | 0.85–1.25 rad/s / 0.12–0.25 | 转向率与侧移；右移结果待记 |
| `camera.near_blind` / `camera.obs_delay` | 0.45 m / 0.10–0.22 s | 头部相机安装关系与链路延迟；A1 待实测 |
| `camera.drop_prob` / `bearing_sigma` / `distance_sigma` | 0.01–0.05 / 0.010–0.035 rad / 0.020–0.070 m | 检测与测距误差；A1 目标 ≤0.20 m、A2 待实测 |
| `camera.depth_missing_prob` | 0.010–0.040 | 对齐深度缺失；RGB-D 链路待建 |
| `kt.v_max` | 1.10–1.45 m/s | 车手约定最大外跑速度；现场约定待确认 |
| `leash.length` / 舒适带 | 2.60 m / 0.85–1.75 m | 有效绳长现场量测待补；舒适带由绳长与延迟推算 |
| `shield.max_obs_age` | 0.60 s | 可靠观测最大年龄；PRD A4 要求 0.5 s 内撤销行走意图 |

**训练**对上述缺测参数按 `randomization.ranges` 做范围随机化；**评估关闭随机化**，
保证两个策略在同一组参数与轨迹上公平对比。

---

## 6. 可复现性

- 所有随机源由种子控制：轨迹 `seed`、环境 `env.reset(seed=...)`、PPO `seed=20261207`；
  训练并行环境的首次 reset 各自固定种子。
- `artifacts/trajectories/*.json` 保存每帧时间戳、位置、朝向、速度、行为状态与生成脚本，
  `index.json` 给出轨迹清单与分组。
- `artifacts/checkpoints/` 保存 `ppo_final.zip`、`config_final.json`、`manifest_final.json`
  （含权重名、种子、timesteps、版本、训练耗时、训练/留出轨迹清单）、
  `reproduce_final.sh`（原始启动命令）、`train_log_final.jsonl`（逐回合指标）、训练曲线 PNG。
- 训练关闭渲染，回放时才打开；相同配置回放同一段数据可复现关键状态转换（PRD A7 的离线对应）。

---

## 7. 实测结果（v2 最终交付）

完整数据见 **`artifacts/reports/comparison.md`** 与 `comparison.json`（逐轨迹指标、分项奖励、
限制层原因、PPO 输在哪些场景的归因、v1→v2 奖励漏洞对照）。

| 指标（10 条轨迹均值） | 规则基线 | PPO | 判读 |
| --- | ---: | ---: | --- |
| 累计奖励 | -6.30 | **-3.33** | PPO 分数更高 |
| 可见时间占比 | **63.2%** | 40.6% | 规则明显更好 |
| 超绳长次数 / 时长 | 2.00 / 6.27 s | **0.80 / 1.93 s** | PPO 更少（但见下方判读） |
| 丢失后重获时间 | **0.60 s** | 1.04 s | 规则更好 |
| 碰撞 / 绕身次数 | 0 / **1.6** | 0 / 3.3 | 规则更好 |
| 舒适区内无谓移动 | **0.81 s** | 4.70 s | 规则更好 |
| 站桩 / 旋转占比 | 53.0% / 29.1% | 70.6% / 11.0% | PPO 站桩明显偏高 |

- **训练**：120000 timesteps / 4 并行环境 / 135 s / 536 回合，回合奖励首 10 均值 **-28.88** → 末 10 均值 **-4.46**（v2 奖励尺度，不与 v1 直接比较）。
- **结论**：PPO 总分更高，但按行为口径规则基线更好——可见率低 22.6pp、无谓移动多 3.89 s、绕身多 1.7 次、站桩 70.6%。
  PPO 超绳长更少更可能是「G1 留在 KT 活动区中心不做跟随」的结果，而非跟随质量更好。
  规则在 `mat_approach`（+10.28 vs -0.97）、`edge_cross`（-7.56 vs -8.09）、`holdout_0902` 三条轨迹上获胜，
  并排回放可直接对照。
- **真机准入**：PRD 第 5 节要求「零安全退化且有一项行为指标改善」才进入真机影子推理；
  本轮 PPO 在可见时间、绕身、无谓移动、重获时间上均退化，**不满足准入门槛**，只交付离线结果。
- **两轮留档**：首轮（v1）发现并修复了「目标不可见即可绕过站桩扣分」的奖励漏洞，
  证据保存在 `comparison_v1.md` / `comparison_v1.json` / `ppo_v1_legacy.zip` /
  `03_compare_v1_sniff_then_dash.mp4`；修复后 PPO 的 `idle_exploit` 扣分从 -0.71 变为 -4.33。
- **回放（45 s / 20 fps）**：`artifacts/reports/01_baseline_sniff_then_dash.mp4`（规则 + 观察窗口）、
  `artifacts/reports/03_compare_sniff_then_dash.mp4`（规则 / PPO 左右并排，同一条 KT 轨迹）。

> 训练结果按实测报告，未做调参美化；现场并排展示时优先看可见性与无谓移动，而不是只看累计奖励。

---

## 8. 已知局限与真机接入点

- 相机是几何视锥 + 遮挡模型，没有真实 RGB 图像与 YOLO 检测；深度缺失是概率模型。
- G1 运动是一阶加减速 + 转向率上限，未模拟足式步态、打滑与运控 FSM。
- 牵引绳是虚拟绳，超绳长只记失败事件，不对 KT 轨迹做任何截断；
  实绳形变、缠腿、快速脱开仍需现场验证（PRD 第 3 节）。
- 两个策略虽用同一种子，但 G1 位姿不同会导致可见性不同，传感器噪声序列会分叉；
  这是仿真内生的策略—观测耦合，不是评估偏置。
- 换真机时：把 `camera.py` 的 `Detection` 换成 RGB-D + YOLO11n + 对齐深度输出，
  把 `g1_dynamics.py` 换成宇树高层运动接口（请求 / 应答 / 里程计），
  `action_shield.py` 保持为唯一运动出口并加上带期限的速度命令与运动许可。
