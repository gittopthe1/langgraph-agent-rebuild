"""工具 1：本地知识库检索（字符 n-gram 关键词 + 可选 BGE 向量召回）。

设计要点：
- 只有超过相关性阈值的片段才会作为证据返回，避免"任意问题都能召回"；
- 真实 BGE 可用时才允许"仅向量命中"的片段进入结果；哈希兜底向量只是
  词形近似，不参与召回或排序，避免给无关问题制造虚假命中；
- 返回片段的 char_start / char_end 与原文严格对齐，回答可逐字复核。
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .base import Tool, ToolError
from .embedding import EmbeddingIndex

DEFAULT_MIN_SCORE = 0.05
# 至少两个有效 bigram 重合才算证据：单个常见词（如「建议」「数据」）命中
# 短标题片段曾让无关问题（股票、确诊、世界杯）被误答，见外部评测报告。
DEFAULT_MIN_OVERLAP = 2

# 常见功能词 bigram：只从查询侧剔除，避免"系统/怎么/说明"这类词造成虚假召回
_STOP_BIGRAMS = {
    "系统", "怎么", "什么", "如何", "这个", "那个", "一个", "我们", "你们",
    "可以", "能否", "是否", "请问", "请检", "检索", "查询", "说明", "回答",
    "介绍", "一下", "为什", "哪些", "哪个", "怎样", "多少",
}

# 通用同义词扩展：口语说法与文档用词不一致时补上文档侧常见说法，
# 只增加查询 bigram，不改变证据本身。无向量模型时的关键词召回补强。
_SYNONYMS = {
    "运动": "活动",
    "一周": "每周",
    "双手": "洗手",
    "清洁": "洗手",
    "时长": "时间",
    "达标": "建议",
}


class KnowledgeSearchArgs(BaseModel):
    query: str = Field(min_length=1, description="检索问题")
    top_k: int = Field(default=3, ge=1, le=10, description="返回片段数量")


def _char_ngrams(text: str, n: int = 2) -> list[str]:
    cleaned = re.sub(r"\s+", "", text)
    return [cleaned[i : i + n] for i in range(max(0, len(cleaned) - n + 1))]


class KnowledgeSearchTool(Tool):
    """对本地知识库做关键词/向量混合召回，返回带来源和字符位置的证据片段。"""

    name = "knowledge_search"
    description = (
        "检索本地知识库中的证据片段。用于回答项目指标、事实定义、操作说明类问题。"
        "返回片段包含文档名、原文和字符位置，回答必须引用这些证据。"
        "当问题与知识库无关时返回空结果，调用方应据此拒答。"
    )
    args_schema = KnowledgeSearchArgs
    failures_are_deterministic = True

    def __init__(
        self,
        knowledge_dir: str | Path,
        use_vector: bool | None = None,
        min_score: float | None = None,
        min_overlap: int | None = None,
    ) -> None:
        self.docs: list[dict[str, Any]] = []
        self._load(Path(knowledge_dir))
        if not self.docs:
            raise ToolError("知识库为空", error_type="empty_knowledge_base", retryable=False)
        # 文档 n-gram 只和文档本身有关，加载时算一次即可，避免每次查询重复扫描
        self.doc_ngrams: list[Counter[str]] = [
            Counter(_char_ngrams(doc.get("_index_text", doc["text"]))) for doc in self.docs
        ]
        self.doc_ngram_totals: list[int] = [sum(counter.values()) for counter in self.doc_ngrams]

        if min_score is not None:
            self.min_score = min_score
        else:
            try:
                self.min_score = float(os.getenv("AGENT_KNOWLEDGE_MIN_SCORE", DEFAULT_MIN_SCORE))
            except ValueError:
                self.min_score = DEFAULT_MIN_SCORE
        if min_overlap is not None:
            self.min_overlap = min_overlap
        else:
            try:
                self.min_overlap = int(os.getenv("AGENT_KNOWLEDGE_MIN_OVERLAP", DEFAULT_MIN_OVERLAP))
            except ValueError:
                self.min_overlap = DEFAULT_MIN_OVERLAP
        self.use_vector = (
            os.getenv("AGENT_USE_VECTOR", "1") == "1" if use_vector is None else use_vector
        )
        self.embedder: EmbeddingIndex | None = None
        self.vector_index: dict[str, Any] = {}
        if self.use_vector:
            try:
                self.embedder = EmbeddingIndex()
                self.vector_index = self.embedder.build(self.docs)
                if self.embedder.is_fallback:
                    # 哈希兜底向量只是词形近似，不参与召回或排序，避免引入噪声
                    self.vector_index = {}
            except Exception:
                self.embedder = None  # 向量索引失败不影响关键词召回

    def _load(self, root: Path) -> None:
        """按空行切段，并记录片段在原文中的精确字符区间。"""
        if not root.exists():
            return
        for path in sorted(root.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            # 用相对路径作为 source：知识库允许子目录，且证据页要按同一路径回读原文
            try:
                source = path.relative_to(root).as_posix()
            except ValueError:
                source = path.name
            # 标题单独成块时证据只有标题、没有正文（如「# 项目说明」）：
            # 标题不单独返回，而是作为下一段的索引上下文参与召回，
            # 证据正文与字符区间仍只对应下一段原文。
            pending_heading = ""
            for start, end, chunk in _iter_paragraph_spans(text):
                if chunk.startswith("#") and len(chunk) <= 40:
                    pending_heading = chunk.lstrip("#").strip()
                    continue
                doc: dict[str, Any] = {
                    "source": source,
                    "text": chunk,
                    "char_start": start,
                    "char_end": end,
                }
                if pending_heading:
                    doc["_index_text"] = f"{pending_heading} {chunk}"
                    pending_heading = ""
                self.docs.append(doc)

    @staticmethod
    def _query_variants(query: str) -> list[Counter[str]]:
        """整句 + 分句两种查询表示，评分取最高。

        多意图问题（「查询数据集……，并检索手卫生说明」）整句检索会被
        另一半意图稀释；按标点/连接词拆出的子句单独评分可恢复相关片段。
        """
        variants = [query]
        parts = [part.strip() for part in re.split(r"[，。；;、]|并(?=检索|计算|解析|查询)", query)]
        variants.extend(part for part in parts if len(part) >= 4 and part != query)
        counters: list[Counter[str]] = []
        for variant in variants:
            expanded = variant + "".join(
                synonym for term, synonym in _SYNONYMS.items() if term in variant
            )
            counter = Counter(
                n for n in _char_ngrams(expanded) if n not in _STOP_BIGRAMS
            )
            if counter and counter not in counters:
                counters.append(counter)
        return counters

    def run(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not _char_ngrams(query):
            raise ToolError("查询为空", error_type="empty_query")
        variants = self._query_variants(query)
        if not variants:
            return []
        # 代码/编号类精确词（429、CNAME、PM2.5）命中是强信号，单独加权
        exact_tokens = [
            token for token in re.findall(r"[A-Za-z0-9]+(?:\.[0-9]+)?", query)
            if len(token) >= 3 and (any(ch.isalpha() for ch in token) or len(token) == 3)
        ]

        scored: list[tuple[float, dict[str, Any]]] = []
        for doc, d_ngrams, d_total in zip(self.docs, self.doc_ngrams, self.doc_ngram_totals):
            best_score = 0.0
            best_overlap = 0.0
            for q_ngrams in variants:
                # 纯数字 bigram（年份、编号）区分度低，降权计入重合度，避免
                # 「2026 年……」仅靠数字片段命中无关文档；429 这类状态码仍可
                # 配合上下文词共同命中。
                overlap = sum(
                    count * (0.25 if gram.isdigit() else 1.0)
                    for gram, count in (q_ngrams & d_ngrams).items()
                )
                # 分母给短片段设下限：标题类短 chunk 不再因长度短而虚高，
                # 正文片段与标题在同一尺度上竞争。
                score = overlap / math.sqrt(
                    max(1, sum(q_ngrams.values()) * max(d_total, 25))
                )
                if score > best_score:
                    best_score, best_overlap = score, overlap
            if exact_tokens and any(token in doc["text"] for token in exact_tokens):
                best_score += 0.05
                best_overlap = max(best_overlap, float(self.min_overlap))
            # 双重门槛：绝对重合 bigram 数 + 归一化相似度，过滤只共享"系统/如何"等常见词的查询
            if best_overlap >= self.min_overlap and best_score >= self.min_score:
                scored.append((best_score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: dict[str, dict[str, Any]] = {}
        for score, doc in scored[: top_k * 2]:
            results[_key(doc)] = {
                "source": doc["source"],
                "text": doc["text"],
                "char_start": doc["char_start"],
                "char_end": doc["char_end"],
                "score": round(score, 4),
            }

        # 混合检索：仅真实 BGE 可用时补充语义命中并参与排序
        if self.embedder and self.vector_index:
            real_embedding = not self.embedder.is_fallback
            for item in self.embedder.search(query, self.docs, self.vector_index, top_k * 2):
                key = _key(item)
                if key in results:
                    results[key]["semantic_score"] = item["semantic_score"]
                elif real_embedding and item["semantic_score"] >= self.min_score:
                    results[key] = {
                        "source": item["source"],
                        "text": item["text"],
                        "char_start": item["char_start"],
                        "char_end": item["char_end"],
                        "score": 0.0,
                        "semantic_score": item["semantic_score"],
                    }

        use_semantic_rank = self.embedder is not None and not self.embedder.is_fallback
        merged = sorted(
            results.values(),
            key=lambda item: item["score"]
            + (0.3 * item.get("semantic_score", 0.0) if use_semantic_rank else 0.0),
            reverse=True,
        )
        return merged[:top_k]


def _key(doc: dict[str, Any]) -> str:
    return f"{doc['source']}:{doc['char_start']}"


def _iter_paragraph_spans(text: str) -> list[tuple[int, int, str]]:
    """返回 (char_start, char_end, stripped_text)，区间与原文一致。"""
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    block_start: int | None = None
    block: list[str] = []

    def flush() -> None:
        nonlocal block_start, block
        if block_start is None:
            return
        raw = "".join(block)
        stripped = raw.strip()
        if stripped:
            leading = len(raw) - len(raw.lstrip())
            start = block_start + leading
            spans.append((start, start + len(stripped), stripped))
        block_start = None
        block = []

    for line in text.splitlines(keepends=True):
        if line.strip():
            if block_start is None:
                block_start = cursor
            block.append(line)
        else:
            flush()
        cursor += len(line)
    flush()
    return spans
