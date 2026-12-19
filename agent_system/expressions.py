"""从自然语言里抽取算术表达式。

单独成模块是因为规划器（graph）和 Mock LLM 都要用它，而 llm 不能反过来
依赖 graph（会循环依赖）。抽取结果只经过 ast.parse 的语法校验，是否真的
可算由 CalculatorTool 决定。
"""

from __future__ import annotations

import ast
import re

# 表达式候选字符集；eE 用于科学计数法（1e309），孤立字母会被清理掉
_EXPR_CHARS = re.compile(r"[\d.\s+\-*/%()eE]+")
_ISOLATED_E = re.compile(r"(?<![\d.])[eE](?![+\-]?\d)|(?<=[\d.])[eE](?![+\-]?\d)")
_HAS_DIGIT = re.compile(r"\d")


def _is_expression(text: str) -> bool:
    """至少含一个数字和一个二元运算符，才算"算式"而不是"数字"。

    `1e309` 是单个常量而不是二元运算，但它是合法的科学计数法算式，
    交给计算器比让模型心算可靠，所以单独放行。
    """
    if not _HAS_DIGIT.search(text):
        return False
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return False
    if any(isinstance(node, ast.BinOp) for node in ast.walk(tree)):
        return True
    return bool(re.fullmatch(r"\d+(?:\.\d+)?[eE][+\-]?\d+", text))


def extract_expression(query: str) -> str | None:
    """抽取可被 ast 解析的算术表达式，抽不到就返回 None。

    早期实现只截取数字/运算符字符，遇到 `1e309` 会把指数部分丢掉，最终
    计算成 1。这里保留科学计数法，并用 ast 校验候选，避免把纯文本里的
    字母 e 当成表达式。

    只含一个数字的候选（"3 个苹果"、"2024 年"）不是算式，返回 None：
    调用方要的是"可以交给计算器的算式"，不是"文本里出现的数字"。
    """
    # 逐个检查所有数字/运算符片段：问题里先出现的孤立数字（如「每周 150
    # 分钟……：150/7」中的 150）不是算式，不能挡住后面真正的算式。
    for match in _EXPR_CHARS.finditer(query):
        raw = _ISOLATED_E.sub("", match.group(0))
        candidates = [raw.strip(), *raw.split(), raw.strip("+-*/%() ")]
        for candidate in candidates:
            candidate = candidate.strip()
            if not candidate or not _is_expression(candidate):
                continue
            return candidate
    return None
