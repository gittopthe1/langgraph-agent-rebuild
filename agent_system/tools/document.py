"""工具 2：文档解析（按段落/表格/键值对抽取结构化内容）。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .base import Tool, ToolError


class DocumentParseArgs(BaseModel):
    file_name: str = Field(min_length=1, description="知识库目录下的文档相对路径")
    mode: Literal["paragraphs", "kv", "table"] = Field(
        default="paragraphs", description="解析模式：paragraphs / kv / table"
    )


class DocumentParseTool(Tool):
    """解析本地文档，输出段落、键值对或表格行。"""

    name = "document_parse"
    description = (
        "解析指定文档的结构化内容。用于已知文档名、需要抽取参数配置、表格数据或分段内容时。"
        "mode 可选 paragraphs（分段）、kv（键值对）、table（Markdown 表格）。"
    )
    args_schema = DocumentParseArgs
    failures_are_deterministic = True

    def __init__(self, knowledge_dir: str | Path) -> None:
        self.root = Path(knowledge_dir)

    def catalog(self) -> list[str]:
        return sorted(
            path.relative_to(self.root).as_posix() for path in self.root.rglob("*.md")
        )

    def catalog_fields(self) -> dict[str, str]:
        return {"file_name": "文档"}

    def run(self, file_name: str, mode: str = "paragraphs") -> dict[str, Any]:
        # 允许子目录，但 resolve 后必须仍位于知识库根目录内，防止路径穿越
        root = self.root.resolve()
        path = (self.root / file_name).resolve()
        if path != root and root not in path.parents:
            raise ToolError("非法文件名", error_type="invalid_arguments", retryable=False)
        if not path.exists():
            raise ToolError(f"文档不存在: {file_name}", error_type="file_not_found")
        if not path.is_file():
            raise ToolError("目标不是文件", error_type="invalid_arguments", retryable=False)
        text = path.read_text(encoding="utf-8")

        if mode == "paragraphs":
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            return {"file": file_name, "mode": mode, "items": paras}
        if mode == "kv":
            items: list[dict[str, str]] = []
            for line in text.splitlines():
                match = re.match(r"^[\-*]?\s*([^:：]{1,40})[:：]\s*(.+)$", line)
                if match:
                    items.append({"key": match.group(1).strip(), "value": match.group(2).strip()})
            return {"file": file_name, "mode": mode, "items": items}
        if mode == "table":
            rows: list[list[str]] = []
            for line in text.splitlines():
                if line.strip().startswith("|") and not re.match(r"^\s*\|[\s:|-]+\|\s*$", line):
                    rows.append([c.strip() for c in line.strip().strip("|").split("|")])
            return {"file": file_name, "mode": mode, "rows": rows}
        raise ToolError(f"未知解析模式: {mode}", error_type="invalid_arguments", retryable=False)
