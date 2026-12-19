"""把 eval_external/data/elements.csv 转成结构化查询工具可读的 JSON 数据集。

structured_query 工具只读 <data_dir>/<dataset>.json，因此外部评测把 CSV
（便于人工核对来源数据）转换一份 JSON 放到 eval_external/home/data/。
用法：python eval_external/build_dataset.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "data" / "elements.csv"
JSON_PATH = HERE / "home" / "data" / "elements.json"


def main() -> None:
    with CSV_PATH.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    records = [
        {
            "name_zh": row["name_zh"],
            "symbol": row["symbol"],
            "atomic_number": int(row["atomic_number"]),
            "atomic_mass": float(row["atomic_mass"]),
            "category": row["category"],
        }
        for row in rows
    ]
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(records)} records -> {JSON_PATH}")


if __name__ == "__main__":
    main()
