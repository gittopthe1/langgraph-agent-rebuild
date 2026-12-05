"""API 使用示例：启动 uvicorn 后运行本脚本。"""

import httpx

BASE = "http://127.0.0.1:8000"


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=30) as client:
        print(client.get("/health").json())

        first = client.post("/run", json={"query": "检索项目说明"}).json()
        print("回答:", first["answer"][:100])
        print("工具轨迹:", [trace["tool"] for trace in first["tool_trace"]])

        second = client.post(
            "/run",
            json={
                "query": "检索异常处理",
                "thread_id": first["thread_id"],
                "extra_context": "只回答有证据的部分",
                "history": [{"role": "user", "content": "检索项目说明"}],
            },
        ).json()
        print("续跑 thread_id 一致:", second["thread_id"] == first["thread_id"])
        print("统计:", client.get("/stats").json())


if __name__ == "__main__":
    main()
