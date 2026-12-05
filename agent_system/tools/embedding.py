"""可选的向量召回接口：默认尝试加载 BGE，缺依赖时退化为字符哈希向量。

设计成独立模块而不是写死在知识检索工具里，是为了让"关键词召回 + 向量召回"
的混合检索可以单独开关；没有安装 sentence-transformers 时系统仍能运行，
但哈希兜底向量不参与召回与排序。
"""

from __future__ import annotations

import hashlib
import os
from typing import Any


class EmbeddingIndex:
    """轻量向量索引：有 sentence-transformers 时用 BGE，否则退化为字符哈希向量。

    生产环境应替换为 FAISS / Chroma 等专用向量库；这里保持零外部依赖。
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("AGENT_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
        self._model = None
        self._dim = 64

    @property
    def is_fallback(self) -> bool:
        """True 表示没有加载真实 BGE，当前走字符哈希兜底向量。

        兜底向量只做词形近似，不具备语义泛化能力；检索层据此决定
        是否允许"仅向量命中"的片段进入证据，避免无关问题被误召回。
        """
        # 尚未加载（None）也按不可用处理：此时没有可信语义分数
        return not self._model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._model = SentenceTransformer(self.model_name)
                self._dim = self._model.get_sentence_embedding_dimension() or self._dim
            except Exception:
                self._model = False  # 标记不可用，走哈希兜底

        if self._model:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return [vector.tolist() for vector in vectors]

        # 确定性哈希兜底：保证无依赖时混合检索链路仍可测试
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self._dim
            for token in text:
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = digest[0] % self._dim
                vector[index] += 1.0 if digest[1] % 2 else -1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def build(self, docs: list[dict[str, Any]]) -> dict[str, Any]:
        vectors = self._embed([doc["text"] for doc in docs])
        return {"model": self.model_name, "vectors": vectors}

    def search(self, query: str, docs: list[dict[str, Any]], index: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        query_vector = self._embed([query])[0]
        scores = [self._dot(query_vector, vector) for vector in index.get("vectors", [])]
        results: list[tuple[float, dict[str, Any]]] = []
        for score, doc in zip(scores, docs):
            if score > 0:
                item = dict(doc)
                item["semantic_score"] = round(score, 4)
                results.append((score, item))
        results.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in results[:top_k]]
