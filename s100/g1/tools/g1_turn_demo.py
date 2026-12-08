"""Apply fresh, bounded yaw pulses during a single supervised demo window."""
import json
import math
import queue
import sys
import threading
import time


def read_commands(inbox):
    try:
        for line in sys.stdin:
            inbox.put(json.loads(line))
    finally:
        inbox.put(None)


def send_turns(client, expected_fsm, inbox):
    deadline = time.monotonic() + 20.0
    active_until = 0.0

    def stop():
        if client.GetFsmId() != (0, expected_fsm):
            raise RuntimeError('G1 FSM changed or is unavailable')
        if client.SetVelocity(0., 0., 0., .15) != 0:
            raise RuntimeError('G1 stop request failed')

    try:
        while time.monotonic() < deadline:
            try:
                packet = inbox.get(timeout=.10)
            except queue.Empty:
                if active_until and time.monotonic() >= active_until:
                    stop()
                    active_until = 0.0
                continue
            if packet is None:
                break
            yaw = float(packet['vyaw'])
            expires = float(packet['expires'])
            duration = float(packet['duration'])
            if packet['vx'] != 0 or packet['vy'] != 0 or not (
                math.isfinite(yaw) and abs(yaw) <= .35 and 0 < duration <= .30
            ):
                raise ValueError('command exceeds the demo motion limits')
            remaining = expires - time.time()
            if not yaw or not 0 < remaining <= .50:
                if active_until:
                    stop()
                    active_until = 0.0
                continue
            if client.GetFsmId() != (0, expected_fsm):
                active_until = 0.0
                raise RuntimeError('G1 FSM changed or is unavailable')
            remaining = min(expires-time.time(), deadline-time.monotonic(), duration)
            if remaining <= .05:
                continue
            active_until = time.monotonic() + remaining
            if client.SetVelocity(0., 0., yaw, remaining) != 0:
                raise RuntimeError('G1 yaw request failed')
    finally:
        if active_until and client.GetFsmId() == (0, expected_fsm):
            client.SetVelocity(0., 0., 0., .15)


def main():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    expected_fsm = int(sys.argv[1])
    ChannelFactoryInitialize(0, 'eth0')
    client = LocoClient()
    client.SetTimeout(.35)
    client.Init()
    if client.GetFsmId() != (0, expected_fsm):
        raise SystemExit('G1 is not in the verified standing motion FSM')
    inbox = queue.Queue()
    threading.Thread(target=read_commands, args=(inbox,), daemon=True).start()
    send_turns(client, expected_fsm, inbox)


if __name__ == '__main__':
    main()
