"""
retriever.py
------------
Hybrid sparse retriever over the bylaw chunks.

Three complementary scorers
    * BM25            -> exact / stemmed keyword matching (strong baseline)
    * Word TF-IDF     -> unigram + bigram cosine similarity
    * Char TF-IDF     -> character 3-5 grams on cleaned text; robust to
                         spelling variants, dialect and PDF extraction noise

Scores are min-max normalised per query and fused with weights
(`HybridRetriever.weights`). Weights are tuned on the evaluation set in the
notebook.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from arabic_preprocess import ArabicPreprocessor, PreprocessConfig, CONFIGS, DEFAULT_CONFIG
from chunker import Chunk


# --------------------------------------------------------------------------
# BM25 (Okapi) – small self-contained implementation
# --------------------------------------------------------------------------
class BM25:
    def __init__(self, docs: Sequence[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.N = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = self.dl.mean() if self.N else 0.0
        self.tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf: Dict[str, float] = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def scores(self, query: List[str]) -> np.ndarray:
        s = np.zeros(self.N)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    parts: Dict[str, float]
    rank: int


# --------------------------------------------------------------------------
# Hybrid retriever
# --------------------------------------------------------------------------
class HybridRetriever:
    def __init__(
        self,
        chunks: List[Chunk],
        config: PreprocessConfig | None = None,
        weights: Dict[str, float] | None = None,
    ):
        self.chunks = chunks
        self.pp = ArabicPreprocessor(config or CONFIGS[DEFAULT_CONFIG])
        self.weights = weights or {"bm25": 0.2, "tfidf": 0.4, "char": 0.4}

        self.doc_tokens = [self.pp.tokens(c.text) for c in chunks]
        self.bm25 = BM25(self.doc_tokens)

        self.word_vec = TfidfVectorizer(analyzer=self._word_ngrams, sublinear_tf=True)
        self.word_mat = self.word_vec.fit_transform(self.doc_tokens)

        clean_docs = [self.pp.clean(c.text) for c in chunks]
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                        sublinear_tf=True, min_df=1)
        self.char_mat = self.char_vec.fit_transform(clean_docs)

    @staticmethod
    def _word_ngrams(tokens: List[str]) -> List[str]:
        return list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]

    # -- scoring -----------------------------------------------------------
    def component_scores(self, query: str) -> Dict[str, np.ndarray]:
        q_tokens = self.pp.tokens(query, is_query=True)
        bm = self.bm25.scores(q_tokens)
        tf = (self.word_mat @ self.word_vec.transform([q_tokens]).T).toarray().ravel()
        ch = (self.char_mat @ self.char_vec.transform([self.pp.clean(query)]).T).toarray().ravel()
        return {"bm25": bm, "tfidf": tf, "char": ch}

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> List[Hit]:
        comps = self.component_scores(query)
        if mode == "hybrid":
            fused = sum(self.weights.get(n, 0.0) * _minmax(v) for n, v in comps.items())
        else:
            fused = comps[mode]
        order = np.argsort(-fused)[:k]
        return [
            Hit(self.chunks[i], float(fused[i]),
                {n: float(v[i]) for n, v in comps.items()}, r + 1)
            for r, i in enumerate(order)
        ]

    # -- helper used by the answerer ------------------------------------------
    def query_coverage(self, query: str, hit: Hit) -> float:
        """IDF-weighted fraction of query terms found in the chunk (0..1)."""
        q = set(self.pp.tokens(query, is_query=True))
        if not q:
            return 0.0
        doc = set(self.doc_tokens[hit.chunk.id])
        unseen = max(self.bm25.idf.values())          # a term absent from the whole bylaw is highly informative
        w = lambda t: self.bm25.idf.get(t, unseen)
        w_all = sum(w(t) for t in q)
        w_hit = sum(w(t) for t in q if t in doc)
        return w_hit / w_all if w_all else 0.0
