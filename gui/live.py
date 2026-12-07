"""Sensor inputs. No robot command publishers."""
import array
import math
from pathlib import Path
import struct
import subprocess
import threading
import time

import cv2
import numpy as np


def brief(obj, limit=64):
    if hasattr(obj, 'get_fields_and_field_types'):
        return {k: brief(getattr(obj, k), limit) for k in obj.get_fields_and_field_types()}
    if isinstance(obj, (list, tuple, array.array, np.ndarray, bytes)):
        values = [brief(v, limit) for v in obj[:limit]]
        if len(obj) > limit:
            values.append(f'… 共 {len(obj)} 项')
        return values
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return round(obj, 5) if math.isfinite(obj) else None
    return obj if isinstance(obj, (int, bool, str)) else str(obj)


def ros_inputs(store, external_head_source):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs_py import point_cloud2
    from server import cloud_view, depth_view

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('kt_sensor_viewer', enable_rosout=False, start_parameter_services=False)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    subs = {}
    last = {}
    next_scan = 0
    bridge = None

    def handle(msg, name, role):
        nonlocal bridge
        key = (name, role)
        now = time.monotonic()
        if now-last.get(key, 0) < 0.25:
            return
        last[key] = now
        try:
            if role == 'cloud':
                p = point_cloud2.read_points(msg, field_names=['x','y','z'])
                if getattr(getattr(p, 'dtype', None), 'names', None):
                    xyz = np.column_stack([p[k].ravel() for k in ('x','y','z')])
                else:
                    xyz = np.asarray(list(p), dtype=np.float32).reshape(-1, 3)
                store.measure(role, dict(cloud_view(xyz), frame=msg.header.frame_id))
            elif role == 'odom':
                store.measure(role, dict(position=brief(msg.pose.pose.position), twist=brief(msg.twist.twist)))
            elif role == 'raw':
                with store.lock:
                    if name == store.selected:
                        store.measure('raw', dict(topic=name, fields=brief(msg)))
            elif role in ('rgb', 'depth'):
                if bridge is None:
                    from cv_bridge import CvBridge
                    bridge = CvBridge()
                if role == 'depth':
                    img = bridge.imgmsg_to_cv2(msg, 'passthrough')
                    if msg.encoding == '32FC1':
                        img = np.nan_to_num(img) * 1000
                    elif msg.encoding not in ('16UC1', 'mono16'):
                        raise ValueError(msg.encoding)
                    img = depth_view(img)
                else:
                    img = bridge.imgmsg_to_cv2(msg, 'bgr8')
                store.put(role, img)
            elif role == 'body':
                store.measure(role, dict(imu=brief(msg.imu_state), motor_q=[
                    brief(m.q) for m in msg.motor_state], mode=brief(getattr(msg,'mode_machine',''))))
            else:
                store.measure(role, brief(msg))
            with store.lock:
                store.notes.pop(name, None)
        except Exception as exc:
            with store.lock:
                store.notes[name] = str(exc)

    def role_for(name, typ):
        n = name.lower()
        if n == '/utlidar/cloud_livox_mid360': return 'cloud'
        if n == '/state_estimator/odom_pelvis': return 'odom'
        if n.endswith('/lowstate') and 'LowState' in typ: return 'body'
        if 'bmsstate' in typ.lower(): return 'battery'
        if typ == 'sensor_msgs/msg/Imu' or 'imustate' in typ.lower(): return name
        if not external_head_source and typ == 'sensor_msgs/msg/Image':
            if 'aligned_depth_to_color' in n: return 'depth'
            if 'color' in n and 'depth' not in n: return 'rgb'
        return None

    def callback_for(name, role):
        def receive(message):
            handle(message, name, role)
        return receive

    while rclpy.ok():
        if time.monotonic() >= next_scan:
            next_scan = time.monotonic()+1
            topics = {n: ts for n, ts in node.get_topic_names_and_types() if ts}
            with store.lock:
                store.topics = topics
                selected = store.selected
            wanted = {}
            for n, types in topics.items():
                if len(types) != 1 or node.count_publishers(n) == 0:
                    continue
                typ = types[0]
                role = role_for(n, typ)
                if role:
                    wanted[n, role] = typ
                if n == selected:
                    wanted[n, 'raw'] = typ
            for key in set(subs)-wanted.keys():
                node.destroy_subscription(subs.pop(key))
            for (n, role), typ in wanted.items():
                if (n, role) in subs:
                    continue
                try:
                    subs[n, role] = node.create_subscription(
                        get_message(typ), n, callback_for(n, role), qos)
                except Exception as exc:
                    with store.lock:
                        store.notes[n] = str(exc)
        rclpy.spin_once(node, timeout_sec=0.1)


def usb_input(store, path):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            store.put('usb', frame)
            time.sleep(.15)
        raise RuntimeError(f'{path} 未提供视频帧')
    finally:
        cap.release()


def head_input(store, login):
    from server import depth_view
    # Fixed dimensions are part of the companion streamer's wire format.
    width, height = 640, 480
    with subprocess.Popen(['ssh','-T','-o','ConnectTimeout=5','--',login,'~/g1-rgbd-stream'],
                          stdout=subprocess.PIPE) as proc:
        try:
            while True:
                header = proc.stdout.readline(128).split()
                if len(header) != 2 or header[0] != b'RGBD1':
                    raise RuntimeError('G1 相机流已结束，请检查 SSH 和采集程序')
                scale = float(header[1])
                raw = proc.stdout.read(width*height*5)
                if len(raw) != width*height*5:
                    raise RuntimeError('相机数据中断')
                rgb = np.frombuffer(raw, np.uint8, width*height*3).reshape(height,width,3)
                z = np.frombuffer(raw, '<u2', offset=width*height*3).reshape(height,width)
                store.put('rgb', rgb)
                store.put('depth', depth_view(z.astype(np.float32)*scale*1000))
        finally:
            proc.terminate()


def read_sdk_frame(stream):
    header = stream.read(4)
    if len(header) != 4:
        raise RuntimeError('原厂视频服务已结束')
    size = struct.unpack('!I', header)[0]
    if not 0 < size <= 8 * 1024 * 1024:
        raise RuntimeError('原厂视频服务返回了无效帧长度')
    jpeg = stream.read(size)
    if len(jpeg) != size:
        raise RuntimeError('原厂视频帧未传输完整')
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError('原厂视频帧无法解码')
    return jpeg, image.shape[1], image.shape[0]


def sdk_input(store):
    helper = Path(__file__).resolve().parents[1] / 's100/g1/tools/g1_head_frame.py'
    launcher = Path.home() / 'g1/g1-python'
    with subprocess.Popen([str(launcher), str(helper), '--stream'], stdout=subprocess.PIPE) as proc:
        try:
            while True:
                store.put_jpeg('rgb', *read_sdk_frame(proc.stdout))
        finally:
            proc.terminate()


def start(store, args):
    def watch(key, func, *params):
        try:
            func(store, *params)
        except Exception as exc:
            with store.lock:
                store.notes[key] = f'{type(exc).__name__}: {exc}'
    jobs = [('ROS 2', ros_inputs, bool(args.head_ssh) or args.head_sdk)]
    if args.usb:
        jobs.append(('USB', usb_input, args.usb))
    if args.head_ssh:
        jobs.append(('RealSense', head_input, args.head_ssh))
    if args.head_sdk:
        jobs.append(('G1 原厂 RGB', sdk_input))
    for job in jobs:
        threading.Thread(target=watch, args=job, daemon=True).start()
