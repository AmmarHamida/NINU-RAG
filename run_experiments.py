# -*- coding: utf-8 -*-
"""Reproduce every number reported in the project:  python run_experiments.py"""
import json, sys
sys.path.insert(0, "src")
from evaluate import (load_eval, ablation_table, model_comparison, extraction_experiment,
                      answer_metrics)
from chunker import load_chunks
from retriever import HybridRetriever
from answerer import Answerer

chunks, qs = load_chunks("data/chunks.json"), load_eval()
ab = ablation_table(chunks, qs);           ab.to_csv("results/ablation_preprocessing.csv")
cmp_ = model_comparison(chunks, qs);       cmp_.to_csv("results/retriever_comparison.csv")
ext = extraction_experiment("data/bylaw.pdf", chunks, qs); ext.to_csv("results/extraction_repair.csv")
ans = answer_metrics(Answerer(HybridRetriever(chunks)), qs)
json.dump({"answer_level": {k: round(v, 3) for k, v in ans.items()},
           "n_answerable": sum(q["answerable"] for q in qs),
           "n_oos": sum(not q["answerable"] for q in qs),
           "n_chunks": len(chunks)}, open("results/summary.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(ab.round(3), "\n", cmp_.round(3), "\n", ext.round(3), "\n", ans)
