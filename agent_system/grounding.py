"""回答落地校验：检查回答中的事实句与数值能否由本轮证据支撑。

这不是严格的自然语言推理（NLI），而是一个低成本、可解释的启发式校验：
- 把回答拆成句子，剔除来源行与拒答模板；
- 句子中的数值必须出现在证据里，捕获最危险的"编造数字"；
- 句子与证据做字符 bigram 重合，用于估计语义支撑度；
- 工具结果摘要句（"计算结果：…"）只要数值对得上就视为有支撑。

它解决的是"有证据 ≠ 每句话都有依据"这一层：真实 LLM 可能在证据非空时
夹带证据中没有的内容。校验失败的回答会被降级为 uncertain，而不是直接
展示给用户。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CLAIM_SPLIT = re.compile(r"[。！？!?\n；;]+")
_SOURCE_LINE = re.compile(r"^\s*证据来源[:：].*$", re.MULTILINE)
# 列表序号不是事实数字（"1. 项目说明"），校验前先剥离
_LIST_MARKER = re.compile(r"^\s*(?:\d{1,2}[.、)．]\s+|[-*•]\s+)+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_NON_WORD = re.compile(r"[\s\W_]+", re.UNICODE)

# 由工具结果模板化生成的摘要句，允许其数值 + 结构词作为支撑
_TOOL_SUMMARY = re.compile(r"^(计算结果|数据聚合|查询到|文档《|查询结果)")
# 拒答/澄清模板不属于事实断言
_NON_CLAIM_PREFIXES = (
    "信息不足",
    "证据不足",
    "当前信息不足",
    "无法回答",
    "无法给出",
    "请补充",
    "任务终止",
    "模型调用失败",
    "工具返回的证据不足",
)


@dataclass
class GroundingReport:
    claims: int = 0
    supported: int = 0
    coverage: float = 1.0
    unsupported_claims: list[str] = field(default_factory=list)
    numeric_hallucination: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "claims": self.claims,
            "supported": self.supported,
            "coverage": round(self.coverage, 4),
            "unsupported_claims": self.unsupported_claims,
            "numeric_hallucination": self.numeric_hallucination,
        }


def _normalize(text: str) -> str:
    return _NON_WORD.sub("", text.lower())


def _bigrams(text: str) -> set[str]:
    normalized = _normalize(text)
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    return {normalized[i : i + 2] for i in range(len(normalized) - 1)}


def _numbers(text: str) -> list[float]:
    values: list[float] = []
    for raw in _NUMBER.findall(text):
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _number_in(value: float, evidence_numbers: list[float]) -> bool:
    # 精确命中，或是证据数值的合理四舍五入（如计算器 21.428… 答 21.43）：
    # 容差按回答数值的数量级取半个末位，避免把正常取整误判为编造。
    for candidate in evidence_numbers:
        if abs(value - candidate) < 1e-9:
            return True
        if candidate and abs(value - candidate) <= max(0.005, abs(candidate) * 0.001):
            return True
    return False


def split_claims(answer: str) -> list[str]:
    """把回答拆成待校验的事实句。"""
    without_sources = _SOURCE_LINE.sub("", answer)
    claims: list[str] = []
    for raw in _CLAIM_SPLIT.split(without_sources):
        claim = _LIST_MARKER.sub("", raw).strip(" \t\r\n-—:：，,")
        # 纯数字短答（"100"）也是事实断言，必须校验，不能因太短被跳过
        if len(_normalize(claim)) < 4 and not _NUMBER.search(claim):
            continue
        if claim.startswith(_NON_CLAIM_PREFIXES):
            continue
        claims.append(claim)
    return claims


def _claim_supported(claim: str, evidence_text: str, evidence_numbers: list[float]) -> bool:
    claim_numbers = _numbers(claim)
    numbers_ok = all(_number_in(value, evidence_numbers) for value in claim_numbers)

    overlap = len(_bigrams(claim) & _bigrams(evidence_text))
    if _TOOL_SUMMARY.match(claim):
        # 摘要句由工具结果生成，数值必须存在；允许结构词没有字面重合
        return numbers_ok
    if not numbers_ok:
        return False
    if claim_numbers:
        # 带数字的断言至少要有一个词面锚点，避免"数值碰巧命中"
        return overlap >= 1
    claim_bigrams = _bigrams(claim)
    if not claim_bigrams:
        return True
    return overlap >= 2 or overlap / len(claim_bigrams) >= 0.15


def verify_grounding(answer: str, evidence: list[str]) -> GroundingReport:
    """校验回答的每个事实句是否被证据支撑。"""
    claims = split_claims(answer)
    if not claims:
        return GroundingReport()

    evidence_text = "\n".join(evidence)
    evidence_numbers = _numbers(evidence_text)
    unsupported: list[str] = []
    numeric_hallucination = False

    for claim in claims:
        supported = _claim_supported(claim, evidence_text, evidence_numbers)
        if not supported:
            unsupported.append(claim[:160])
            if _numbers(claim):
                numeric_hallucination = True

    supported_count = len(claims) - len(unsupported)
    return GroundingReport(
        claims=len(claims),
        supported=supported_count,
        coverage=supported_count / len(claims),
        unsupported_claims=unsupported,
        numeric_hallucination=numeric_hallucination,
    )
