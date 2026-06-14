#!/usr/bin/env python
"""
TLE轨道预报精度分析 —— 一键运行脚本
用法:
    python run_all.py              # 自动模式（优先用历史数据）
    python run_all.py --mode mc    # 强制用MC模拟
    python run_all.py --historical-dir ../data/historical_tle  # 指定历史数据路径
"""

import os
import sys
import subprocess

# 使用miniconda的python
PYTHON_PATH = r"C:\Users\xiepe\miniconda4\python.exe"

if __name__ == "__main__":
    # 传递所有参数给main.py
    cmd = [PYTHON_PATH, os.path.join(os.path.dirname(__file__), "main.py")] + sys.argv[1:]
    print(f"运行: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)
