"""数据根目录解析：源码运行、可编辑安装、wheel 安装与容器共用一套规则。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def resolve_root(root: str | Path | None = None) -> Path:
    """解析数据根目录，优先级：显式参数 > AGENT_HOME > cwd > 源码目录 > sys.prefix。"""
    if root is not None:
        return Path(root)
    env = os.getenv("AGENT_HOME")
    if env:
        return Path(env)

    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parent.parent,
        # data_files 安装位置：wheel 会把 data/ 装到 sys.prefix
        Path(sys.prefix),
    ]
    for candidate in candidates:
        if (candidate / "data" / "knowledge").is_dir():
            return candidate
    return Path(__file__).resolve().parent.parent
