"""工具 4：数值计算（受限表达式求值，不使用 eval）。"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from pydantic import BaseModel, Field

from .base import Tool, ToolError


class CalculatorArgs(BaseModel):
    expression: str = Field(
        min_length=1,
        description="算术表达式，如 (13-5)/5*100 或 1.5e2",
    )


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval(node.left)
        right = _eval(node.right)
        # 限制幂运算规模，避免 9**9**9 这类表达式长时间占用 CPU
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1_000_000):
            raise ToolError("幂运算规模过大", error_type="invalid_expression", retryable=False)
        return _OPS[type(node.op)](left, right)
    raise ToolError("表达式含不支持的语法", error_type="invalid_expression", retryable=False)


class CalculatorTool(Tool):
    """安全算术计算：仅允许数字与 + - * / % ** 及括号。"""

    name = "calculator"
    description = "计算算术表达式并返回数值结果。用于百分比、差值、均值等计算，不执行代码或访问外部资源。"
    args_schema = CalculatorArgs
    failures_are_deterministic = True

    def run(self, expression: str) -> dict[str, Any]:
        if len(expression) > 200:
            raise ToolError("表达式过长", error_type="invalid_expression", retryable=False)
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ToolError(f"表达式语法错误: {exc}", error_type="invalid_expression") from exc
        try:
            value = _eval(tree)
        except ZeroDivisionError as exc:
            raise ToolError("除数不能为零", error_type="division_by_zero", retryable=False) from exc
        except OverflowError as exc:
            raise ToolError("计算结果超出浮点范围", error_type="invalid_expression", retryable=False) from exc
        # 复数和 inf/nan 不能作为可靠证据：前者无法序列化，后者会让 JSON 变成
        # 非标准形式（Infinity/NaN），前端 JSON.parse 也会失败。
        if not isinstance(value, float) or not math.isfinite(value):
            raise ToolError("计算结果不是有限实数", error_type="invalid_expression", retryable=False)
        return {"expression": expression, "result": round(value, 6)}
