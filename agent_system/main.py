"""命令行入口：直接运行一个任务。"""

from __future__ import annotations

import argparse
import json

from .service import AgentService


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 LangGraph 多工具 Agent")
    parser.add_argument("query", help="任务描述")
    parser.add_argument("--thread-id", help="已有 thread_id 时续跑")
    args = parser.parse_args()

    service = AgentService()
    state = service.run(args.query, thread_id=args.thread_id)
    print(json.dumps(service.snapshot(state), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
