# -*- coding: utf-8 -*-
"""
planner.py
----------
Study-plan layer on top of the bylaw RAG.

It knows the AIE study plan (levels, semesters, credit hours, prerequisites) from
data/curriculum.json and produces *facts* in Arabic that are handed to the LLM
(or shown directly when no LLM is configured):
  * course card  : hours, level/semester, prerequisites, what it unlocks, and
                   whether the student already satisfies the prerequisites
  * suggestion   : open courses (all prerequisites completed) that fit the credit
                   limit of the student's GPA (bylaw Table 4, page 16)

Everything here is deterministic; nothing is invented by a language model.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from arabic_preprocess import normalize_chars, normalize_digits, remove_diacritics

_COURSE_INTENT = re.compile(
    r"(?:متطلب|شرط|شروط|قبل|بعد|تفتح|ينفع|ينفعش|اقدر|اسجل|سجل|ساعات|ساعه|مستوي|ترم|فصل|ماده|مادة|مقرر|"
    r"prereq|prerequisite|pre-req|كود|code)")
_LIST_INTENT = re.compile(r"(?:مواد|مقررات|كورسات|courses|جدول|خطه|خطة)", re.I)
_SEMESTER_INTENT = re.compile(r"(?:مواد|مقررات|كورسات|course|courses|ترم|فصل|semester|year|سنه|سنة|مستوى|المستوى)", re.I)

_SUGGEST_INTENT = re.compile(
    r"(?:اسجل|اسجله|سجل|تسجيل|اقترح|انصح|نصيح|اخد|ادرس|اختار|ايه المواد|إيه المواد|المواد اللي|المقررات اللي|"
    r"الترم الجاي|الفصل الجاي|الفصل القادم|الترم القادم)")


# Course codes transcribed from the official AI Engineering study-plan table (pp. 56-57).
# The repeated elective placeholders intentionally remain generic because the bylaw
# does not assign one fixed course code/name to them.
COURSE_CODES = {
    "Engineering Drawing": "MEC012",
    "Structure Programming": "ELE063",
    "Physics 1": "ENG011",
    "Mathematics 1": "ENG021",
    "Mechanics": "MEC011",
    "Engineering History": "UNI063",
    "Object Oriented Programming": "ELE062",
    "Principles of Manufacturing Engineering": "MEC014",
    "Engineering Chemistry": "ENG014",
    "Physics 2": "ENG012",
    "Analytical Geometry & calculus 1": "ENG022",
    "Probability & statistics": "ENG024",
    "English Language": "UNI072",
    "Data Structure": "ELE171",
    "Measurements & Instruments": "ELE141",
    "Logic Design": "ELE143",
    "Artificial Intelligence": "ELE161",
    "Differential Equations & Numerical Analysis": "ENG121",
    "Scientific Thinking": "UNI151",
    "Electronic circuits": "ELE142",
    "Design & Analysis of algorithm": "ELE162",
    "Computer architecture & Organization": "ELE172",
    "Discrete Mathematics": "ENG122",
    "Machine Learning": "ELE164",
    "Engineering Laws & Ethics": "UNI142",
    "Operating Systems": "ELE271",
    "Computer Networks": "ELE251",
    "Image Processing": "ELE261",
    "Neural Networks": "ELE263",
    "Natural language processing": "ELE265",
    "Database Systems": "ELE262",
    "Embedded Systems": "ELE242",
    "Digital Signal Processing": "ELE224",
    "Knowledge-Based Systems": "ELE264",
    "Optimization Techniques": "ELE266",
    "Computer Vision": "ELE361",
    "AI-Based Programming": "ELE363",
    "Advanced Machine learning": "ELE365",
    "Data Mining": "ELE362",
    "Deep Learning": "ELE364",
    "Robotics Design": "MEC332",
    "Intelligent Recommender Systems": "ELE493",
    "Graduation Project (1)": "ELE491",
    "Intelligent Decision Support Systems": "ELE494",
    "Graduation Project (2)": "ELE492",
}


def _n(text: str) -> str:
    t = normalize_digits(normalize_chars(remove_diacritics(text.lower())))
    t = re.sub(r"[؟،؛٪٬٫]", " ", t)                 # Arabic punctuation lives inside the Arabic block
    t = re.sub(r"[^\w\s&()\-\u0600-\u06FF]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def limits_for_gpa(gpa: Optional[float], season: str = "main") -> Dict[str, int]:
    """Bylaw Table 4 (page 16): maximum hours / courses by semester GPA."""
    g = 2.0 if gpa is None else gpa
    if g >= 3.0:
        main, summer = (21, 7), (9, 3)
    elif g >= 2.0:
        main, summer = (18, 6), (8, 3)
    else:
        main, summer = (14, 5), (5, 2)
    h, c = summer if season == "summer" else main
    return {"hours": h, "courses": c}


class Curriculum:
    def __init__(self, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.program = data["program"]
        self.note = data.get("semesters_note", "")
        self.unsure = [tuple(e) for e in data.get("unsure_edges", [])]
        self.courses: Dict[str, dict] = {c["id"]: c for c in data["courses"]}
        self.order = [c["id"] for c in data["courses"]]
        self.unlocks: Dict[str, List[str]] = defaultdict(list)
        for c in self.courses.values():
            for p in c["prerequisites"]:
                self.unlocks[p].append(c["id"])
        self._index = self._build_index()

    # ------------------------------------------------------------ lookup
    def _build_index(self) -> List[tuple]:
        pats = []
        for cid, c in self.courses.items():
            if c["placeholder"]:
                continue
            names = {c["name"], c["ar"], *c["aliases"]}
            if cid in COURSE_CODES:
                names.add(COURSE_CODES[cid])
            for nm in names:
                if nm and len(_n(nm)) >= 3:
                    pats.append((_n(nm), cid))
        pats.sort(key=lambda x: -len(x[0]))            # longest first: "advanced machine learning" before "machine learning"
        return pats

    def find_in_text(self, text: str) -> List[str]:
        t = f" {_n(text)} "
        found: List[str] = []
        for pat, cid in self._index:
            if cid in found:
                continue
            m = re.search(rf"(?<![\w\u0600-\u06FF]){re.escape(pat)}(?![\w\u0600-\u06FF])", t)
            if m:
                found.append(cid)
                t = t[:m.start()] + " " * (m.end() - m.start()) + t[m.end():]   # blank the match
        return found

    def match_names(self, names: List[str]) -> List[str]:
        return [n for n in names if n in self.courses]

    # ------------------------------------------------------- derived info
    def missing_prereqs(self, cid: str, completed: set) -> List[str]:
        return [p for p in self.courses[cid]["prerequisites"] if p not in completed]

    def available(self, completed: set, season: str = "unknown") -> List[str]:
        out = []
        for cid in self.order:
            c = self.courses[cid]
            if cid in completed or c["placeholder"] or self.missing_prereqs(cid, completed):
                continue
            if season == "fall" and c["semester"] != 1:
                continue
            if season == "spring" and c["semester"] != 2:
                continue
            out.append(cid)
        return out

    def _depth(self, cid: str) -> int:
        """How many courses (transitively) depend on this one."""
        seen, stack = set(), list(self.unlocks.get(cid, []))
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(self.unlocks.get(x, []))
        return len(seen)

    # ------------------------------------------------------------ outputs
    def card(self, cid: str, completed: Optional[set] = None) -> str:
        c = self.courses[cid]
        sem = "الأول (خريف)" if c["semester"] == 1 else "الثاني (ربيع)"
        code = COURSE_CODES.get(cid)
        code_txt = f" – الكود {code}" if code else ""
        parts = [f"مقرر {c['name']} ({c['ar']}){code_txt}: {c['hours']} ساعات معتمدة، في الخطة بالمستوى {c['level']} الفصل {sem}، "
                 f"وتصنيفه: {c['category_ar']}."]
        if c["prerequisites"]:
            parts.append("متطلبه السابق: " + "، ".join(c["prerequisites"]) + ".")
        else:
            parts.append("لا يوجد له متطلب سابق مرسوم في الخطة.")
        nxt = self.unlocks.get(cid, [])
        if nxt:
            parts.append("يُفتح بعده: " + "، ".join(nxt) + ".")
        if completed is not None and (completed or True):
            if cid in completed:
                parts.append("الطالب خلّصه بالفعل.")
            else:
                miss = self.missing_prereqs(cid, completed)
                parts.append("الطالب مستوفي المتطلبات السابقة ويقدر يسجله." if not miss
                             else "الطالب لسه ناقصه: " + "، ".join(miss) + " قبل ما يسجله.")
        if any(cid in e for e in self.unsure):
            parts.append("(تنبيه: هذا المتطلب مأخوذ من رسم الخطة وغير مؤكد بعد.)")
        return " ".join(parts)

    def suggest(self, completed: set, gpa: Optional[float], season: str = "unknown") -> dict:
        lim = limits_for_gpa(gpa, "summer" if season == "summer" else "main")
        pool = [] if season == "summer" else self.available(completed, season)
        # lowest level first, then the courses that unlock the most others
        pool.sort(key=lambda cid: (self.courses[cid]["level"], -self._depth(cid), self.courses[cid]["semester"]))
        picked, hours, uni = [], 0, 0
        for cid in pool:
            c = self.courses[cid]
            if hours + c["hours"] > lim["hours"] or len(picked) >= lim["courses"]:
                continue
            if c["category"] == "university" and uni >= 2:       # bylaw: max 2 university-requirement courses
                continue
            picked.append(cid)
            hours += c["hours"]
            uni += c["category"] == "university"
        return {"picked": picked, "hours": hours, "limit": lim, "pool": pool}

    def suggestion_text(self, completed: set, gpa: Optional[float], season: str = "unknown") -> str:
        s = self.suggest(completed, gpa, season)
        lim = s["limit"]
        if season == "summer":
            return (f"الفصل الصيفي: حد أقصى {lim['hours']} ساعات و{lim['courses']} مقررات حسب المعدل. "
                    "الصيفي عادةً للتعويض أو الإعادة، والخطة لا تحدد له مقررات جديدة.")
        if not s["picked"]:
            return "لا توجد مقررات مفتوحة له حسب المقررات المسجلة كمنجزة؛ راجع قائمة المقررات المنجزة أو الفصل المحدد."
        lines = [f"{self.courses[c]['name']} ({self.courses[c]['ar']}، {self.courses[c]['hours']} ساعات، "
                 f"مستوى {self.courses[c]['level']} ف{self.courses[c]['semester']})" for c in s["picked"]]
        gpa_txt = f"معدله الفصلي {gpa:g}" if gpa is not None else "معدله غير معروف (استُخدم حد 18 ساعة كتقدير)"
        more = [c for c in s["pool"] if c not in s["picked"]]
        txt = (f"اقتراح محسوب من الخطة والمتطلبات السابقة: {gpa_txt}، فالحد الأقصى {lim['hours']} ساعة و{lim['courses']} مقررات. "
               f"المقترح ({s['hours']} ساعة): " + "؛ ".join(lines) + ".")
        if more:
            txt += " مقررات مفتوحة أخرى بديلة: " + "، ".join(more[:8]) + "."
        return txt

    # --------------------------------------------------- semester lookup
    def semester_facts(self, query: str) -> List[str]:
        """Deterministic lookup for 'مواد الترم الأول سنة تانية' (year and/or semester)."""
        q = _n(query)
        year_patterns = [
            (0, r"(?:السنه|سنه|السنة|سنة|المستوى|مستوى|مستوي|level|فرقه)\s*(?:ال)?(?:الاولى|اولى|اول|الأولى|الأول|1)\b"),
            (1, r"(?:السنه|سنه|السنة|سنة|المستوى|مستوى|مستوي|level|فرقه)\s*(?:ال)?(?:التانيه|تانيه|الثانيه|ثانيه|التاني|تاني|الثاني|ثاني|2)\b"),
            (2, r"(?:السنه|سنه|السنة|سنة|المستوى|مستوى|مستوي|level|فرقه)\s*(?:ال)?(?:التالته|تالتة|الثالثه|ثالثه|الثالث|ثالث|3)\b"),
            (3, r"(?:السنه|سنه|السنة|سنة|المستوى|مستوى|مستوي|level|فرقه)\s*(?:ال)?(?:الرابعه|رابعه|الرابع|رابع|4)\b"),
            (4, r"(?:السنه|سنه|السنة|سنة|المستوى|مستوى|مستوي|level|فرقه)\s*(?:ال)?(?:الخامسه|خامسه|الخامس|خامس|5)\b"),
        ]
        level = next((lv for lv, pat in year_patterns if re.search(pat, q)), None)
        sem_words = r"(?:الترم|ترم|التيرم|تيرم|الفصل|فصل|semester)"
        sem_patterns = [
            (1, sem_words + r"\s*(?:ال)?(?:الاول|اول|الأول|الأولى|first|1)\b"),
            (2, sem_words + r"\s*(?:ال)?(?:التاني|تاني|الثاني|ثاني|second|2)\b"),
        ]
        semester = next((sm for sm, pat in sem_patterns if re.search(pat, q)), None)
        if (level is None and semester is None) or not _SEMESTER_INTENT.search(q):
            return []
        # Without a year, only answer clear "list the courses" questions, so that
        # "هل اسجل X في الترم الاول" still goes to the course card / registration logic.
        if level is None and not _LIST_INTENT.search(q):
            return []
        levels = [level] if level is not None else list(range(5))
        sems = [semester] if semester is not None else [1, 2]
        blocks = []
        for lv in levels:
            for sm in sems:
                selected = [c for c in self.courses.values() if c["level"] == lv and c["semester"] == sm]
                if not selected:
                    continue
                lines, total = [], 0
                for c in selected:
                    code = COURSE_CODES.get(c["id"], "يحدد حسب المقرر الاختياري")
                    total += c["hours"]
                    lines.append(f"- {c['name']} ({c['ar']}) – {code} – {c['hours']} ساعات معتمدة")
                sem_label = "الأول" if sm == 1 else "الثاني"
                blocks.append(f"السنة {lv + 1}، الفصل {sem_label}:\n" + "\n".join(lines)
                              + f"\nإجمالي الساعات: {total} ساعة معتمدة.")
        if not blocks:
            return ["لم أجد مقررات مسجلة لهذا المستوى والفصل في بيانات الخطة."]
        head = "معلومة من خطة الدراسة (برنامج هندسة الذكاء الاصطناعي، ص 56-57): "
        if level is None:
            head += "الطالب لم يحدد السنة، فالمقررات معروضة لكل السنوات؛ اعرضها له مرتبة حسب السنة وقل له يحدد سنته لو عايز تفاصيل أكتر.\n"
        return [head + "\n\n".join(blocks)]

    # --------------------------------------------------- answerer interface
    def facts_for(self, query: str, student: Optional[dict]) -> List[str]:
        """Return Arabic fact strings relevant to `query` (empty if none)."""
        student = student or {}
        completed = set(self.match_names(student.get("completed", [])))
        have_profile = bool(student.get("completed"))
        gpa = student.get("gpa")
        season = student.get("season", "unknown")
        q = _n(query)
        facts: List[str] = self.semester_facts(query)
        if facts:
            return facts
        mentioned = self.find_in_text(query)
        if mentioned and _COURSE_INTENT.search(q):
            for cid in mentioned[:3]:
                facts.append("معلومة من خطة الدراسة: " + self.card(cid, completed if have_profile else None))
        if not mentioned and _SUGGEST_INTENT.search(q):
            if have_profile:
                facts.append("معلومة محسوبة من خطة الدراسة: " + self.suggestion_text(completed, gpa, season))
            else:
                facts.append("ملاحظة: الطالب لم يحدد المقررات التي أنهاها؛ اطلب منه اختيارها من القائمة الجانبية "
                             "(ملفي الدراسي) ليُقترح عليه تسجيل دقيق، وإلا اشرح له الخطة العامة بالمستويات.")
        return facts

    # ------------------------------------------------------------- display
    def by_level(self):
        for lv in range(0, 5):
            for sem in (1, 2):
                yield lv, sem, [c for c in self.courses.values() if c["level"] == lv and c["semester"] == sem]
