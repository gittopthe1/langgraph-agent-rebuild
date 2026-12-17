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
DEFAULT_MIN_OVERLAP = 1

# 常见功能词 bigram：只从查询侧剔除，避免"系统/怎么/说明"这类词造成虚假召回
_STOP_BIGRAMS = {
    "系统", "怎么", "什么", "如何", "这个", "那个", "一个", "我们", "你们",
    "可以", "能否", "是否", "请问", "请检", "检索", "查询", "说明", "回答",
    "介绍", "一下", "为什", "哪些", "哪个", "怎样", "多少",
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
            Counter(_char_ngrams(doc["text"])) for doc in self.docs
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
            for start, end, chunk in _iter_paragraph_spans(text):
                self.docs.append(
                    {
                        "source": source,
                        "text": chunk,
                        "char_start": start,
                        "char_end": end,
                    }
                )

    def run(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        raw_ngrams = _char_ngrams(query)
        if not raw_ngrams:
            raise ToolError("查询为空", error_type="empty_query")
        q_ngrams = Counter(n for n in raw_ngrams if n not in _STOP_BIGRAMS)
        if not q_ngrams:
            return []

        q_total = sum(q_ngrams.values())
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc, d_ngrams, d_total in zip(self.docs, self.doc_ngrams, self.doc_ngram_totals):
            overlap = sum((q_ngrams & d_ngrams).values())
            score = overlap / math.sqrt(max(1, q_total * d_total))
            # 双重门槛：绝对重合 bigram 数 + 归一化相似度，过滤只共享"系统/如何"等常见词的查询
            if overlap >= self.min_overlap and score >= self.min_score:
                scored.append((score, doc))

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
