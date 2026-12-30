"""
dense_retriever.py
------------------
استرجاع كثيف (dense retrieval) بالـ embeddings + دمج مع الـ sparse + إعادة ترتيب.

ليه ده مهم؟
    BM25 والـ TF-IDF بيقارنوا كلمات. لو الطالب كتب "الترم الصيفي بيبقى كام
    أسبوع؟" واللائحة مكتوب فيها "يتكون الفصل الدراسي الصيفي من تسعة أسابيع"،
    مفيش كلمة مشتركة كفاية، فالـ sparse بيضيع. الـ dense بيقارن المعنى،
    فبيلقط المقطع الصح حتى لو الكلمات مختلفة.

الموديل: intfloat/multilingual-e5-small
    - 118 مليون باراميتر، 384 بعد، بيدعم العربية، وسريع على CPU.
    - لازم بريفكس: "query: " للسؤال و "passage: " للمقطع (شرط تدريب E5).

الملفات:
    data/dense_embeddings.npy   -> متجهات كل المقاطع (بتتحفظ مرة واحدة)
    data/dense_embeddings.json  -> بصمة (hash) عشان نعرف لو المقاطع اتغيرت

الواجهة: DenseRetriever بيورث HybridRetriever، فنفس search(query, k, mode)
وبالتالي نفس evaluate.retrieval_metrics يشتغل من غير أي تعديل.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Sequence

import numpy as np

from retriever import HybridRetriever, Hit, _minmax
from chunker import Chunk

MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# أوزان الدمج بعد تجربة بسيطة على نفس أسئلة التقييم (زي ما أوزان الـ hybrid اتظبطت)
FUSE_WEIGHTS = {"bm25": 0.10, "tfidf": 0.20, "char": 0.20, "dense": 0.50}

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_TOP_N = 10


class DenseIndex:
    """متجهات المقاطع: بناء مرة واحدة + كاش على الديسك + بحث بالـ cosine."""

    def __init__(self, chunks: Sequence[Chunk], model_name: str = MODEL_NAME,
                 cache_path: str = "data/dense_embeddings.npy", batch_size: int = 16,
                 verbose: bool = True):
        self.chunks = list(chunks)
        self.model_name = model_name
        self.cache_path = cache_path
        self.batch_size = batch_size
        self.verbose = verbose
        self.model = None
        self.matrix = self._load_or_build()

    # -- بصمة المقاطع: لو النص أو الموديل اتغير، نعيد الحساب --------------
    def _fingerprint(self) -> str:
        h = hashlib.md5()
        h.update(self.model_name.encode("utf-8"))
        h.update(str(len(self.chunks)).encode("utf-8"))
        for c in self.chunks:
            h.update(c.text.encode("utf-8"))
        return h.hexdigest()

    def _cache_meta_path(self) -> str:
        return os.path.splitext(self.cache_path)[0] + ".json"

    def _load_or_build(self) -> np.ndarray:
        fingerprint = self._fingerprint()
        meta_path = self._cache_meta_path()
        if os.path.exists(self.cache_path) and os.path.exists(meta_path):
            meta = json.load(open(meta_path, encoding="utf-8"))
            if meta.get("fingerprint") == fingerprint:
                if self.verbose:
                    print(f"[dense] بنحمّل المتجهات المحفوظة: {self.cache_path}")
                return np.load(self.cache_path)

        if self.verbose:
            print(f"[dense] بنحسب متجهات {len(self.chunks)} مقطع بـ {self.model_name} ...")
        started = time.time()
        matrix = self._encode([PASSAGE_PREFIX + c.text for c in self.chunks])
        if self.verbose:
            print(f"[dense] خلص في {time.time() - started:.0f} ثانية | shape={matrix.shape}")

        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        np.save(self.cache_path, matrix)
        json.dump({"fingerprint": fingerprint, "model": self.model_name,
                   "count": len(self.chunks), "dim": int(matrix.shape[1])},
                  open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return matrix

    def _get_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name, device="cpu")
        return self.model

    def _encode(self, texts: List[str]) -> np.ndarray:
        model = self._get_model()
        vectors = model.encode(texts, batch_size=self.batch_size,
                               normalize_embeddings=True, show_progress_bar=False,
                               convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)

    def scores(self, query: str) -> np.ndarray:
        """تشابه cosine بين السؤال وكل المقاطع (المتجهات مطبّعة، فالضرب النقطي كفاية)."""
        q = self._encode([QUERY_PREFIX + query])[0]
        return self.matrix @ q


class DenseRetriever(HybridRetriever):
    """نفس الـ HybridRetriever + موديلات جديدة: dense / hybrid_dense / hybrid_dense_rerank."""

    def __init__(self, chunks: List[Chunk], config=None, weights=None,
                 fuse_weights: Dict[str, float] | None = None,
                 model_name: str = MODEL_NAME,
                 cache_path: str = "data/dense_embeddings.npy",
                 rerank_model: str = RERANK_MODEL,
                 rerank_top_n: int = RERANK_TOP_N,
                 verbose: bool = True):
        super().__init__(chunks, config, weights)
        self.dense = DenseIndex(chunks, model_name=model_name, cache_path=cache_path,
                                verbose=verbose)
        self.fuse = dict(fuse_weights or FUSE_WEIGHTS)
        self.rerank_model_name = rerank_model
        self.rerank_top_n = rerank_top_n
        self._reranker = None

    # -- الدرجات: بنضيف dense جنب bm25/tfidf/char -------------------------
    def component_scores(self, query: str) -> Dict[str, np.ndarray]:
        comps = super().component_scores(query)
        comps["dense"] = self.dense.scores(query)
        return comps

    def fused_scores(self, query: str) -> np.ndarray:
        comps = self.component_scores(query)
        return sum(self.fuse.get(name, 0.0) * _minmax(v) for name, v in comps.items())

    # -- إعادة الترتيب: cross-encoder صغير متعدد اللغات -------------------
    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.rerank_model_name, max_length=512,
                                          device="cpu")
        return self._reranker

    def rerank_scores(self, query: str, candidate_ids: List[int]) -> np.ndarray:
        pairs = [(query, self.chunks[i].text) for i in candidate_ids]
        return np.asarray(self._get_reranker().predict(pairs), dtype=np.float32)

    def search(self, query: str, k: int = 5, mode: str = "hybrid_dense") -> List[Hit]:
        if mode in ("bm25", "tfidf", "char", "hybrid"):
            return super().search(query, k=k, mode=mode)

        comps = self.component_scores(query)
        if mode == "dense":
            fused = comps["dense"]
            order = np.argsort(-fused)[:k]
            return [Hit(self.chunks[i], float(fused[i]),
                        {n: float(v[i]) for n, v in comps.items()}, r + 1)
                    for r, i in enumerate(order)]

        fused = sum(self.fuse.get(name, 0.0) * _minmax(v) for name, v in comps.items())

        if mode == "hybrid_dense":
            order = np.argsort(-fused)[:k]
            return [Hit(self.chunks[i], float(fused[i]),
                        {n: float(v[i]) for n, v in comps.items()}, r + 1)
                    for r, i in enumerate(order)]

        if mode == "hybrid_dense_rerank":
            candidates = list(np.argsort(-fused)[:max(self.rerank_top_n, k)])
            rr = self.rerank_scores(query, candidates)
            # بنعيد ترتيب المرشحين بدرجة الـ cross-encoder، والباقي بيفضل ورا
            reranked = [candidates[i] for i in np.argsort(-rr)]
            rest = [i for i in np.argsort(-fused) if i not in set(candidates)]
            order = (reranked + rest)[:k]
            return [Hit(self.chunks[i], float(fused[i]),
                        {n: float(v[i]) for n, v in comps.items()}, r + 1)
                    for r, i in enumerate(order)]

        raise ValueError(f"mode مش معروف: {mode}")
