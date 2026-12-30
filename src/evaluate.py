"""
evaluate.py
-----------
Reproducible evaluation of the RAG system.

Retrieval  : Hit@1 / Hit@3 / Hit@5 / MRR
             (a retrieved chunk is relevant if it contains ANY gold phrase)
Answering  : Key-fact recall  (answer text contains one of the expected keys)
Abstention : accuracy on out-of-scope questions (system must say "not found")
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Dict, List

import pandas as pd

from answerer import Answerer
from chunker import Chunk, load_chunks, build_chunks
from pdf_extract import extract_pages
from eval_utils import norm_match
from retriever import HybridRetriever
from arabic_preprocess import CONFIGS, DEFAULT_CONFIG, PreprocessConfig


def load_eval(path: str = "data/eval_questions.json") -> List[dict]:
    return json.load(open(path, encoding="utf-8"))


def is_relevant(chunk: Chunk, gold: List[str]) -> bool:
    t = norm_match(chunk.text)
    return any(norm_match(g) in t for g in gold)


def retrieval_metrics(retr: HybridRetriever, questions: List[dict],
                      mode: str = "hybrid", k: int = 5) -> Dict[str, float]:
    qs = [q for q in questions if q["answerable"]]
    h1 = h3 = h5 = rr = 0.0
    for q in qs:
        hits = retr.search(q["question"], k=k, mode=mode)
        rel = [is_relevant(h.chunk, q["gold"]) for h in hits]
        if any(rel[:1]): h1 += 1
        if any(rel[:3]): h3 += 1
        if any(rel[:5]): h5 += 1
        for i, r in enumerate(rel, 1):
            if r:
                rr += 1 / i
                break
    n = len(qs)
    return {"Hit@1": h1 / n, "Hit@3": h3 / n, "Hit@5": h5 / n, "MRR": rr / n}


def answer_metrics(answerer: Answerer, questions: List[dict]) -> Dict[str, float]:
    key_hits, n_ans = 0, 0
    abstain_ok, n_oos = 0, 0
    wrong_abstain = 0
    for q in questions:
        a = answerer.answer(q["question"])
        if q["answerable"]:
            n_ans += 1
            blob = norm_match(" ".join(e["sentence"] for e in a.evidence) if a.evidence else a.text)
            if a.confident and any(norm_match(k) in blob for k in q["keys"]):
                key_hits += 1
            if not a.confident:
                wrong_abstain += 1
        else:
            n_oos += 1
            if not a.confident:
                abstain_ok += 1
    return {
        "Key-fact recall": key_hits / n_ans,
        "Abstention acc (OOS)": abstain_ok / n_oos if n_oos else float("nan"),
        "False abstain rate": wrong_abstain / n_ans,
    }


def ablation_table(chunks: List[Chunk], questions: List[dict],
                   configs: Dict[str, PreprocessConfig] | None = None,
                   mode: str = "bm25") -> pd.DataFrame:
    """Effect of each preprocessing step on retrieval (BM25 by default so the
    effect of preprocessing is isolated from the fusion)."""
    rows = []
    for name, cfg in (configs or CONFIGS).items():
        r = HybridRetriever(chunks, cfg)
        m = retrieval_metrics(r, questions, mode=mode)
        rows.append({"Pipeline": name, **m})
    return pd.DataFrame(rows).set_index("Pipeline")


def model_comparison(chunks: List[Chunk], questions: List[dict],
                     cfg: PreprocessConfig | None = None) -> pd.DataFrame:
    r = HybridRetriever(chunks, cfg or CONFIGS[DEFAULT_CONFIG])
    rows = []
    for mode in ["bm25", "tfidf", "char", "hybrid"]:
        rows.append({"Retriever": mode, **retrieval_metrics(r, questions, mode=mode)})
    return pd.DataFrame(rows).set_index("Retriever")


# --------------------------------------------------------------------------
# Experiment E0 – value of the PDF-level repairs (page-level relevance)
# --------------------------------------------------------------------------
def gold_pages(chunks: List[Chunk], q: dict) -> set:
    pages = set()
    for c in chunks:
        if is_relevant(c, q["gold"]):
            pages.update(range(c.page_start, c.page_end + 1))
    return pages


def extraction_experiment(pdf_path: str, reference_chunks: List[Chunk],
                          questions: List[dict], k: int = 5) -> pd.DataFrame:
    """Compare three ways of turning the PDF into chunks. Relevance is judged
    at PAGE level (gold pages come from the reference chunks) so that chunk
    sets with different boundaries remain comparable."""
    qs = [q for q in questions if q["answerable"]]
    gp = [gold_pages(reference_chunks, q) for q in qs]

    naive = [{"page": p.number, "text": p.text} for p in extract_pages(pdf_path, repair=False)]
    fixed = [{"page": p.number, "text": p.text} for p in extract_pages(pdf_path, repair=True)]
    no_repair_cfg = replace(CONFIGS[DEFAULT_CONFIG], clean_noise=False,
                            repair_split_words=False, fix_font_errors=False)
    arms = {
        "E0a naive PDF text (no repair)": (build_chunks(naive, clean=False), no_repair_cfg),
        "E0b + lam-alef ligature repair": (build_chunks(fixed, clean=False), no_repair_cfg),
        "E0c + noise/word/font-error repair (full)": (build_chunks(fixed, clean=True), CONFIGS[DEFAULT_CONFIG]),
    }
    rows = []
    for name, (chs, cfg) in arms.items():
        r = HybridRetriever(chs, cfg)
        h1 = h3 = h5 = rr = 0.0
        for q, pages in zip(qs, gp):
            hits = r.search(q["question"], k=k)
            rel = [h.chunk.page_start in pages for h in hits]
            h1 += any(rel[:1]); h3 += any(rel[:3]); h5 += any(rel[:5])
            for i, x in enumerate(rel, 1):
                if x:
                    rr += 1 / i
                    break
        n = len(qs)
        rows.append({"Extraction": name, "#chunks": len(chs), "Hit@1": h1 / n,
                     "Hit@3": h3 / n, "Hit@5": h5 / n, "MRR": rr / n})
    return pd.DataFrame(rows).set_index("Extraction")


if __name__ == "__main__":
    chunks = load_chunks("data/chunks.json")
    qs = load_eval()
    print("== Ablation of preprocessing (BM25) ==")
    print(ablation_table(chunks, qs).round(3).to_string())
    print("\n== Retriever comparison (proposed preprocessing) ==")
    print(model_comparison(chunks, qs).round(3).to_string())
    print("\n== E0: PDF extraction repairs (page-level relevance) ==")
    print(extraction_experiment("data/bylaw.pdf", chunks, qs).round(3).to_string())
    r = HybridRetriever(chunks)
    print("\n== Answer-level ==")
    print({k: round(v, 3) for k, v in answer_metrics(Answerer(r), qs).items()})
