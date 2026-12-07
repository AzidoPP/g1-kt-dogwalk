#!/usr/bin/env bash
# 在仓库根目录执行；Python 3.12 + sim/requirements.txt
set -e
.venv/Scripts/python.exe sim/scripts/train_ppo.py --timesteps 120000 --seed 20261207 --tag final --n-envs 4
