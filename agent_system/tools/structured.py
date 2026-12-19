"""工具 3：结构化数据查询（只读条件过滤 + 聚合）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .base import Tool, ToolError


class StructuredQueryArgs(BaseModel):
    dataset: str = Field(description="数据集名称，如 metrics")
    # 值允许数字/布尔：模型按 value=0.62 过滤是很自然的写法，统一转成字符串比较
    filters: dict[str, Any] = Field(default_factory=dict, description="字段过滤条件，值按字符串比较")
    aggregate: Literal["list", "count", "mean", "max", "min", "sum"] = Field(
        default="list", description="聚合方式：list / count / mean / max / min / sum"
    )
    sort_by: str | None = Field(
        default=None, description="排序字段，如 value；仅 aggregate=list 时生效"
    )
    order: Literal["asc", "desc"] = Field(default="asc", description="排序方向")
    limit: int | None = Field(default=None, ge=1, le=100, description="返回条数上限，仅 list 时生效")


class StructuredQueryTool(Tool):
    """对 JSON 数据集做只读查询与聚合，结果可回溯到记录。"""

    name = "structured_query"
    description = (
        "查询结构化数据集（如评测指标表），支持字段过滤、排序、数量限制"
        "与 count/mean/max/min/sum 聚合。当问题涉及具体数值、排名、汇总时使用。"
    )
    args_schema = StructuredQueryArgs
    failures_are_deterministic = True

    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir)

    def catalog(self) -> list[str]:
        return sorted(path.stem for path in self.root.glob("*.json"))

    def catalog_fields(self) -> dict[str, str]:
        return {"dataset": "数据集"}

    @staticmethod
    def _sort_key(value: Any) -> tuple[int, Any]:
        """数值与字符串分开排序，避免跨类型比较抛 TypeError。"""
        if isinstance(value, bool):
            return (0, float(value))
        if isinstance(value, (int, float)):
            return (0, float(value))
        if isinstance(value, str):
            return (1, value)
        return (2, str(value))

    def run(
        self,
        dataset: str,
        filters: dict[str, Any] | None = None,
        aggregate: str = "list",
        sort_by: str | None = None,
        order: str = "asc",
        limit: int | None = None,
    ) -> Any:
        if not re.fullmatch(r"[\w-]+", dataset):
            raise ToolError("非法数据集名称", error_type="invalid_arguments", retryable=False)
        path = self.root / f"{dataset}.json"
        if not path.exists():
            raise ToolError(f"数据集不存在: {dataset}", error_type="dataset_not_found")
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ToolError("数据集格式错误", error_type="invalid_dataset", retryable=False)

        filters = filters or {}
        # `_field` 是指定聚合字段的元参数，不参与行过滤
        field = str(filters.get("_field", "value"))
        row_filters = {key: value for key, value in filters.items() if key != "_field"}
        # 统一按字符串比较，既支持 {"project": "alpha"}，也支持 {"value": 0.62}
        matched = [
            row
            for row in rows
            if all(str(row.get(key, "")) == str(value) for key, value in row_filters.items())
        ]

        if sort_by:
            if sort_by not in {key for row in rows for key in row}:
                raise ToolError(f"排序字段不存在: {sort_by}", error_type="invalid_arguments")
            matched = sorted(matched, key=lambda row: self._sort_key(row.get(sort_by)), reverse=order == "desc")

        if aggregate == "list":
            if limit is not None:
                matched = matched[:limit]
            return {"count": len(matched), "rows": matched}
        if limit is not None:
            raise ToolError("limit 仅支持 aggregate=list", error_type="invalid_arguments")
        if aggregate == "count":
            return {"count": len(matched)}
        if aggregate not in {"mean", "max", "min", "sum"}:
            raise ToolError(f"不支持的聚合方式: {aggregate}", error_type="invalid_arguments")

        if rows and field not in {key for row in rows for key in row}:
            raise ToolError(
                f"字段不存在: {field}", error_type="invalid_arguments", retryable=False
            )
        try:
            values = [float(row[field]) for row in matched if field in row]
        except (TypeError, ValueError) as exc:
            raise ToolError(f"字段 {field} 不是数值类型", error_type="invalid_dataset") from exc
        if not values:
            raise ToolError(f"无可用于 {aggregate} 的数值字段", error_type="empty_result")
        return {
            "aggregate": aggregate,
            "field": field,
            "value": {
                "mean": lambda: round(sum(values) / len(values), 4),
                "max": lambda: max(values),
                "min": lambda: min(values),
                "sum": lambda: round(sum(values), 4),
            }[aggregate](),
            "n": len(values),
        }
