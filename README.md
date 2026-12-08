# 陪它遛弯

**PlusPlus · DDC 2026 地瓜机器人开发者大会黑客松**

让宇树 G1 学会陪伴散步。实验中，由人遥控 TianRacer KT 模拟小狗突然停下、跑远或转向。G1 通过感知判断它的位置和周围障碍，为等待、跟随和停止提供依据。

[查看项目的原版印刷海报](docs/陪它遛弯-印刷.pdf)

[产品需求与验收条件](docs/PRD.md) · [现场开发待办](docs/TODO.md)

## 系统组成

| 设备 | 职责 |
| --- | --- |
| 宇树 G1 | 提供关节、IMU 和头部传感器数据，作为随行平台 |
| 地瓜 RDK S100 | 机载计算平台，用于运行感知与行为决策程序 |
| TianRacer KT | 由现场人员遥控，作为可控的跟随目标 |
| 调试电脑 | 通过 SSH 访问 S100，并承担开发、训练和数据回放 |

感知方案使用视觉检测定位 KT，并结合深度数据估计距离和方向。激光雷达提供障碍信息。随行策略根据目标距离、方向和路径可用性判断等待、跟随或停止。

## 调试连接

S100 的 `eth0` 通过机载网线直连 G1 的 RJ45 接口，在 `192.168.123.0/24` 网段接收 DDS。S100 通过 `wlan0` 加入调试网，地址为 `192.168.77.10/24`。电脑保留原来的上网 Wi-Fi，并用以太网接调试路由器的 LAN 口。

[队友接入说明](docs/network/access.md) · [调试接线图（PDF）](docs/network/g1-dual-network.pdf) · [TikZ 源文件](docs/network/g1-dual-network.tex)

登录 S100 后，可以读取 G1 状态或取一帧头部相机的彩色图。

~~~bash
ssh sunrise@192.168.77.10
~/g1/g1-status
~/g1/g1-head-frame ~/g1/head.jpg
~~~

头部取图通过宇树原厂视频服务获取 1920×1080 JPEG。此接口返回彩色帧，深度与配准需要单独的采集链路。

ROS 2 Humble 环境使用 CycloneDDS 和宇树消息类型。加载设备环境后，可以检查 `/lowstate` 是否收到真机数据。

~~~bash
source ~/g1/ros-env.sh
ros2 topic echo /lowstate unitree_hg/msg/LowState --once --field tick --qos-reliability best_effort
~~~

设备端环境依赖 [Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python) 和 [Unitree ROS 2](https://github.com/unitreerobotics/unitree_ros2)。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `src/` | 项目的 ROS 2 工作区源码目录 |
| `s100/g1/` | 部署在 S100 的 `~/g1/` 下的状态读取、原厂相机取帧、录包脚本和 DDS 配置 |
| `s100/kt_walk_demo/` | 外接相机采集、ArUco 方位与 MID-360 检查工具 |
| `gui/` | 浏览器观测台、相机输入与 KT 数据标注 |
| `docs/` | 印刷海报、接线、产品需求和现场待办 |

## 观测台与 KT 数据采集

电脑接入调试网后，在项目目录用 PowerShell 启动观测台。

~~~powershell
.\gui\Start-S100.ps1
~~~

打开 http://192.168.77.10:8765 查看 G1 头部彩色图、雷达点云和 ROS 遥测。脚本把当前提交同步到 S100 上独立的 Git 工作树，采集的数据统一写到 `~/workspaces/g1-kt-dogwalk/data/kt/`。使用外侧有线维护口时加 `-Address 192.168.127.10` 并更换浏览器地址。需要场边相机时加 `-Usb`。

默认彩色图使用原厂 DDS 视频服务。需要对齐深度时加 `-HeadCamera`，它会用 G1 开发机上的 g++ 和 librealsense2 构建采集程序，随后通过 SSH 接收彩色和深度帧。

点「冻结标注」，沿 KT 车身拖框，然后点「保存样本」。也可以勾选「空场负样本」。保存内容包括 JPEG、YOLO 标签和来源信息。每次启动生成独立场次，划分训练和测试数据时按场次留出。

可在电脑上用已采集的样本回放。安装 NumPy 和 OpenCV 后运行 `python gui/server.py --replay ..`，打开 http://127.0.0.1:8765。

## 用无标记 KT 录像训练识别

从 G1 头部视角录近、中、远和左右横穿，补一段车接近下沿然后驶出画面。充电时也可以从接近 G1 的高度用手机横拍。每次走位单独录像，留出另一个场次验证和一条完整视频做最终预览。

~~~powershell
python gui/server.py --label-video 'D:/captures/kt-run-01.mp4' --sample-fps 2
~~~

打开 http://127.0.0.1:8765，用「下一采样帧」挑帧，冻结并圈住 KT 车身。空场勾选负样本，分不清目标的帧可跳过。标注保存在 `data/kt/video/<场次>/`，每条录像单独启动一次。下例把两次不同录像的真实场次目录交给训练和验证。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$runs = (Resolve-Path runs).Path
& $py vision/kt_yolo.py prepare --train 'data/kt/video/训练场次目录名' --val 'data/kt/video/验证场次目录名' --output data/kt/dataset-v1
.\.venv\Scripts\yolo.exe detect train 'model=runs/yolo11n.pt' 'data=data/kt/dataset-v1/data.yaml' epochs=15 imgsz=640 batch=8 device=0 workers=0 amp=False "project=$runs" 'name=kt-v1'
& $py vision/kt_yolo.py preview --weights runs/kt-v1/weights/best.pt --video 'D:/captures/kt-demo.mp4' --output runs/kt-demo-boxes.mp4
~~~

预览输出检测框、分数、接近画面边缘的方向和无检测帧，逐帧结果写入同名 JSONL。边缘预警使用画面四周 15% 的区域。它用于复看识别与出画时机，角度和距离仍需用真机画面标定。

## S100 板端识别与深度录屏

现场使用 G1 开发机采集 RealSense 彩色图并对齐深度，S100 通过机载网口接收数据，在 CPU 上用 OpenCV DNN 跑单类别 KT 模型。预览左侧为彩色画面与检测框，右侧为对齐深度。两张浏览器标签页已验证可同时刷新，板端识别框已用一张 KT 样本核对。现场实车检出和距离精度仍待记录。

训练机将单类别权重导出为固定输入的 ONNX，如 `yolo export model=best.pt format=onnx imgsz=320 opset=12 simplify=False`。把模型与 `vision/s100_preview.py` 放到 S100。G1 开发机上编译并运行相机流，下例使用现场安装的 ROS Noetic RealSense 库路径。

~~~bash
# G1 开发机，仓库根目录
lib=/opt/ros/noetic/lib/aarch64-linux-gnu
g++ -O2 -std=c++14 -I/opt/ros/noetic/include gui/g1_rgbd.cpp \
  -L"$lib" -Wl,-rpath,"$lib" -lrealsense2 -o ~/g1-rgbd-stream
python3 s100/g1/tools/rgbd_bridge.py

# S100，仓库根目录
python3 vision/s100_preview.py /path/to/best.onnx --rgbd 192.168.123.164
~~~

电脑打开 `http://192.168.127.10:8766/`。这套页面用于观察和录屏，现场可用遥控器独立操作。

## G1 原地朝向 KT 演示

已有 YOLO 检测录像和 JSONL 后，可以生成带框及动作说明的视频，同时保存每帧的高层速度意图。左转的 `vyaw` 为正，右转为负，前进和侧移速度设为零。

~~~powershell
python vision/kt_turn_demo.py replay --video 'video/video(6).mp4' --detections runs/kt-v1-video6-boxes.jsonl --output runs/kt-v1-turn-review.mp4
~~~

先按上文启动 S100 观测台。在普通 PC 终端用 4070 运行实时识别和动作预览。按 Q 或 Esc 退出。

~~~powershell
.\.venv\Scripts\python.exe vision/kt_turn_demo.py live --viewer http://192.168.77.10:8765 --weights runs/detect/runs/kt-v1/weights/best.pt
~~~

实时预览默认只显示和打印指令。确认 G1 起身、站稳、手动接管和一次短转身都成功，并已读到完成转身时的 FSM 后，才在空场为上述命令追加 `--g1-ssh sunrise@192.168.77.10 --fsm 已验证的FSM数字`。控制段依赖 S100 的 `~/g1/g1-python` 和 G1 高层 SDK。终端输入 `TURN` 放行一次最多 20 秒的演示。策略发短时原地转向脉冲，画面丢失、过期、车贴近画面下沿或进入中心时输出零速度意图，控制段核对 FSM，退出时撤销仍生效的转向。
