"""
answerer.py
-----------
Turns retrieved chunks into an answer.

Two modes
  * extractive (default, offline, no API key): picks the most relevant
    sentences from the top chunks and returns them with page citations.
    The answer can only contain text that really exists in the bylaw, so it
    cannot hallucinate.
  * LLM (optional): if ANTHROPIC_API_KEY is set, the retrieved passages are
    given to Claude, which writes a fluent Arabic answer grounded ONLY in
    those passages and cites page numbers.

If the evidence is weak the system abstains instead of guessing.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from llm import LLMClient, LLMError, get_client
from prompts import (SYSTEM_PROMPT, CONTEXT_TEMPLATE, NO_CONTEXT_TEMPLATE, CHAT_TEMPLATE,
                     GREETING_REPLY, THANKS_REPLY)
from pathlib import Path
from planner import Curriculum
from retriever import HybridRetriever, Hit

_CURR: Optional[Curriculum] = None


def get_curriculum() -> Optional[Curriculum]:
    global _CURR
    if _CURR is None:
        f = Path(__file__).resolve().parent.parent / "data" / "curriculum.json"
        _CURR = Curriculum(f) if f.exists() else None
    return _CURR

MIN_COVERAGE = 0.15          # evaluated across the retrieved candidate set
MIN_CHAR_COS = 0.06          # evaluated across the retrieved candidate set
ABSTAIN_TEXT = ("ما لقيتش إجابة واضحة للسؤال ده في اللائحة. جرّب تصيغه بشكل تاني أو اسأل شئون الطلاب.")

_GREET = re.compile(r"^\s*(?:ا?هلا(?:ً)?|اهلين|مرحب\w*|السلام عليكم|سلام|صباح الخير|مساء الخير|هاي|hi|hello|hey|ازيك|إزيك|ازيكم|عامل ايه|عامل إيه|يا باشا|(?:انت|إنت) مين|من انت|مين انت)\W*$", re.I)
_THANKS = re.compile(r"^\s*(?:شكرا\w*|تسلم\w*|متشكر\w*|ميرسي|thanks|thank you|جزاك الله خير\w*)\W*$", re.I)

_REG_INTENT = re.compile(r"(?:اسجل|تسجيل|سجل|ساعات|ساعه|مواد|ماده|مقرر|مقررات|ثقل|حمل|اخد|ادرس|اختار)")
_GPA_NUM = re.compile(r"(?:gpa|جي بي ايه|معدل\w*|تراكمي|فصلي)\D{0,25}?(اقل من|أقل من|<)?\s*(\d(?:[.,]\d{1,2})?)"
                      r"|(\d(?:[.,]\d{1,2})?)\s*(?:gpa|جي بي ايه)", re.I)


def rule_hints(query: str) -> List[str]:
    """Deterministic facts computed from bylaw Table 4 (page 16) when the
    student states a GPA and asks about registration load."""
    from arabic_preprocess import normalize_digits
    q = normalize_digits(query.lower())
    if not _REG_INTENT.search(q):
        return []
    m = _GPA_NUM.search(q)
    if not m:
        return []
    below = bool(m.group(1))
    num = m.group(2) or m.group(3)
    try:
        g = float(num.replace(",", "."))
    except ValueError:
        return []
    if not 0 <= g <= 4:
        return []
    if below:
        g -= 0.01
    if g >= 3.0:
        band, main, summer = "3.00 أو أكبر", "21 ساعة معتمدة بحد أقصى وبحيث لا تزيد عن 7 مقررات", "9 ساعات بحد أقصى (3 مقررات)"
    elif g >= 2.0:
        band, main, summer = "من 2.00 إلى أقل من 3.00", "18 ساعة معتمدة بحد أقصى وبحيث لا تزيد عن 6 مقررات", "8 ساعات بحد أقصى (3 مقررات)"
    else:
        band, main, summer = "أقل من 2.00", "14 ساعة معتمدة بحد أقصى وبحيث لا تزيد عن 5 مقررات", "5 ساعات بحد أقصى (مقرران)"
    return [f"معلومة محسوبة من جدول رقم (4) – صفحة 16: لطالب معدله الفصلي {band}: الفصل الرئيسي (خريف/ربيع) "
            f"{main}، والفصل الصيفي {summer}. ويلزم أن يسجل مقرراً واحداً على الأقل (أو اثنين حسب الفئة) من مقررات تخصص البرنامج، "
            f"ولا يزيد عن مقررين من متطلبات الجامعة في الفصل الرئيسي، وبعد استشارة المرشد الأكاديمي."]


_SENT_SPLIT = re.compile(r"(?<=[.؟!])\s+|\s+(?=\d{1,2}\s?\.\s)|\s+(?=[أبجدهوزحطيكلمنسعفصقرشتثخذضظغ]\s?-\s)")


@dataclass
class Answer:
    text: str
    hits: List[Hit]
    confident: bool
    mode: str = "extractive"
    evidence: List[dict] = field(default_factory=list)   # [{"sentence","page","heading"}]
    coverage: float = 0.0
    llm_error: str = ""


def _sentences(text: str, max_len: int = 260) -> List[str]:
    """Split a chunk into sentence-like units (bylaw text is often unpunctuated)."""
    out: List[str] = []
    for part in _SENT_SPLIT.split(text):
        part = part.strip()
        if len(part) < 12:
            continue
        while len(part) > max_len:                  # cut very long units at a word boundary
            cut = part.rfind(" ", 0, max_len)
            cut = cut if cut > 60 else max_len
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if len(part) >= 12:
            out.append(part)
    return out


class Answerer:
    def __init__(self, retriever: HybridRetriever, n_sentences: int = 5,
                 min_coverage: float = 0.15, min_char: float = 0.06,
                 top_k: int = 8):
        self.r = retriever
        self.n = n_sentences
        self.min_cov = min_coverage
        self.min_char = min_char
        self.k = top_k

    # ---------------------------------------------------------------- core
    def answer(self, query: str, use_llm: bool = False, history: Optional[List[dict]] = None,
               student: Optional[dict] = None) -> Answer:
        """history: previous turns [{'role': 'user'|'assistant', 'content': str}] (text only)."""
        history = history or []
        client = get_client() if use_llm else None

        # 1) small talk -> no retrieval
        if _GREET.match(query) or _THANKS.match(query):
            canned = THANKS_REPLY if _THANKS.match(query) else GREETING_REPLY
            text, err = canned, ""
            if client:
                text, err = self._ask_llm(client, CHAT_TEMPLATE.format(question=query), history, canned)
            return Answer(text, [], True, "chat", [], 1.0, err)

        # 2) retrieval (short follow-ups get the previous user question as context)
        search_q = query
        if len(self.r.pp.tokens(query, is_query=True)) <= 2:
            prev = [m["content"] for m in history if m["role"] == "user"]
            if prev:
                search_q = f"{prev[-1]} {query}"
        # Use more candidates than the final answer needs. Dense results can be
        # semantically right even when the sparse token-overlap score is low.
        hits = self.r.search(search_q, k=max(self.k, 8) if client else self.k)
        hints = rule_hints(query)
        curr = get_curriculum()
        plan = curr.facts_for(query, student) if curr else []
        hints = hints + plan

        # Confidence is assessed across the candidate set, not only rank-1.
        # This avoids rejecting a correct passage merely because another noisy
        # chunk happened to be ranked first.
        coverage = max((self.r.query_coverage(search_q, h) for h in hits[:8]), default=0.0)
        char_cos = max((h.parts.get("char", 0.0) for h in hits[:8]), default=0.0)
        dense_cos = max((h.parts.get("dense", 0.0) for h in hits[:8]), default=0.0)
        has_dense = any("dense" in h.parts for h in hits)
        weak = (not hits) or (
            coverage < self.min_cov and char_cos < self.min_char
            and (not has_dense or dense_cos < 0.35)
        )

        def _passages(n: int = 8) -> str:
            parts = [f"[صفحة {h.chunk.page_start}] ({h.chunk.heading or h.chunk.chapter})\n{h.chunk.text}"
                     for h in hits[:n]]
            return "\n\n".join(hints + parts)

        # 3) weak evidence: with an LLM we still hand over the passages and let the model
        #    say honestly what is (not) covered; offline we abstain.
        if weak and not hints:
            if client and hits:
                note = ("ملاحظة: المقاطع التالية قد لا تكون وثيقة الصلة. استخدم منها فقط ما يخص السؤال، "
                        "ولو مفيش إجابة قول كده بوضوح.\n\n")
                text, err = self._ask_llm(
                    client, CONTEXT_TEMPLATE.format(passages=note + _passages(8), question=query),
                    history, ABSTAIN_TEXT)
                if not err:
                    return Answer(text, hits, True, "llm", [], coverage)
                return Answer(ABSTAIN_TEXT, hits, False, "abstain", [], coverage, err)
            text, err = ABSTAIN_TEXT, ""
            if client:
                text, err = self._ask_llm(client, NO_CONTEXT_TEMPLATE.format(question=query), history, ABSTAIN_TEXT)
            return Answer(text, hits, False, "abstain", [], coverage, err)

        # 4) grounded answer
        evidence = self._best_sentences(search_q, hits) if hits else []
        # If semantic retrieval found a strong passage but sentence token overlap
        # is weak (common with Arabic paraphrases), preserve the passage itself
        # instead of returning an empty or unrelated extractive answer.
        if not evidence and hits and has_dense and dense_cos >= 0.35:
            evidence = [{"sentence": h.chunk.text[:900], "page": h.chunk.page_start,
                         "heading": h.chunk.heading, "chapter": h.chunk.chapter,
                         "score": round(h.score, 3)} for h in hits[:2]]
        hint_ev = []
        for h in hints:
            if h.startswith("ملاحظة"):
                continue                               # notes are instructions for the LLM, not answers
            from_plan = h.startswith("معلومة من خطة") or h.startswith("معلومة محسوبة من خطة")
            h = re.sub(r"^معلومة (?:محسوبة )?(?:من خطة الدراسة|محسوبة من جدول رقم \(4\) – صفحة 16): ?", "", h) if from_plan else h
            hint_ev.append({"sentence": h, "page": 0 if from_plan else 16,
                            "heading": "خطة الدراسة" if from_plan else "جدول رقم (4)",
                            "chapter": "خطة الدراسة" if from_plan else "الباب الثالث", "score": 9.9})
        if hint_ev:                                   # computed facts stand alone (no unrelated chunk sentences appended)
            evidence = hint_ev
        fallback = " ".join(e["sentence"] for e in evidence)
        if client:
            text, err = self._ask_llm(
                client, CONTEXT_TEMPLATE.format(passages=_passages(), question=query), history, fallback)
            if not err:
                return Answer(text, hits, True, "llm", evidence, coverage)
            return Answer(fallback, hits, True, "extractive", evidence, coverage, err)
        return Answer(fallback, hits, True, "extractive", evidence, coverage)

    # ------------------------------------------------------- LLM call
    @staticmethod
    def _ask_llm(client: LLMClient, user_msg: str, history: List[dict], fallback: str):
        msgs = [{"role": m["role"], "content": m["content"]} for m in history[-4:]]
        msgs.append({"role": "user", "content": user_msg})
        # providers require the conversation to start with a user turn
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        try:
            return client.chat(SYSTEM_PROMPT, msgs, max_tokens=450, temperature=0.2), ""
        except LLMError as e:          # bad key / quota / network -> fall back, keep the error for the UI
            return fallback, str(e)

    # ------------------------------------------------- extractive selection
    def _best_sentences(self, query: str, hits: List[Hit]) -> List[dict]:
        """Score every sentence of the top chunks against the query, keep the
        best ones and attach the sentence that follows each of them (answers
        in the bylaw frequently continue in the next sentence)."""
        q_base = set(self.r.pp.tokens(query))                     # what the student actually wrote
        q_exp = set(self.r.pp.tokens(query, is_query=True)) - q_base   # synonyms added by query expansion
        idf = self.r.bm25.idf
        pool = []                                   # (score, hit, idx_in_chunk, sentences)
        for hit in hits[:8]:
            sents = _sentences(hit.chunk.text)
            for i, s in enumerate(sents):
                toks = set(self.r.pp.tokens(s))
                overlap = (sum(idf.get(t, 1.0) for t in q_base & toks)
                           + 0.35 * sum(idf.get(t, 1.0) for t in q_exp & toks))
                if toks and overlap > 0:
                    score = overlap / math.sqrt(len(toks)) / (1 + 0.35 * (hit.rank - 1))
                    pool.append((score, hit, i, sents))
        pool.sort(key=lambda x: -x[0])
        picked, used = [], set()
        for score, hit, i, sents in pool:
            if len(picked) == self.n:
                break
            if (hit.chunk.id, i) in used:
                continue
            used.add((hit.chunk.id, i))
            text = sents[i]
            if i + 1 < len(sents) and (hit.chunk.id, i + 1) not in used:
                used.add((hit.chunk.id, i + 1))
                text = f"{text} {sents[i + 1]}"
            picked.append({"sentence": text, "page": hit.chunk.page_start,
                           "heading": hit.chunk.heading, "chapter": hit.chunk.chapter,
                           "score": round(score, 3)})
        return picked
