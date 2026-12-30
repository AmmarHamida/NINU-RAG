"""
arabic_preprocess.py
--------------------
Arabic NLP pre-processing pipeline used by the RAG system.

Every step is an independent function and can be switched on/off through
`PreprocessConfig`, which is what makes the ablation study in the notebook
possible (baseline = no pre-processing, proposed = full pipeline).

Pipeline order
    1. clean_noise            remove invisible/bidi marks, fix punctuation placed at line start
    2. repair_split_words     re-join words broken by the PDF font ("ال هيكل" -> "الهيكل")
    3. normalize_digits       Arabic-Indic digits -> ASCII digits
    4. remove_diacritics      strip tashkeel
    5. remove_tatweel         strip kashida "ـــ"
    6. normalize_chars        alef / ya / ta-marbuta / hamza normalisation
    7. tokenize               regex word tokenizer (Arabic + Latin + numbers)
    8. remove_stopwords       Arabic stop-word list
    9. stem                   light stemmer (prefix/suffix stripping) or ISRI
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List

# --------------------------------------------------------------------------
# Regular expressions / constants
# --------------------------------------------------------------------------
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TOKEN = re.compile(r"[\u0621-\u064A]+|[A-Za-z]+|\d+(?:\.\d+)?")
_LEADING_PUNCT = re.compile(r"^\s*([.:؛،؟!]+)\s*(.+)$")

# --------------------------------------------------------------------------
# Stop-words (written un-normalised, normalised when loaded)
# --------------------------------------------------------------------------
_STOPWORDS_RAW = """
في من الى إلى على عن مع هذا هذه ذلك تلك هؤلاء الذي التي الذين اللذان اللتان
او أو ثم لكن لكنه بل لا لم لن ما ماذا متى كيف اين أين لماذا هل ان أن إن انه إنه أنه
كان كانت كانوا يكون تكون يكن ليس ليست غير سوى حتى اذا إذا اذ إذ كل بعض اي أي
هو هي هم هن انا أنا نحن انت أنت هما قد قبل بعد عند عندما خلال حيث بين دون ضد
كما مثل نحو الا إلا فقط ايضا أيضا وقد وان وإن وما ولا ولم لم له لها لهم لهن لك
به بها بهم فيه فيها فيهم منه منها منهم عنه عنها عليه عليها عليهم اليه اليها
هناك هنا ذات ذو ولكن بينما بحيث وفقا طبقا حسب بناء على ايه أية
يجوز يجب يتم تم يتم يمكن يمكنه ينبغي وذلك لذلك ولذلك كذلك ايضا
بشأن بخصوص نظير مقابل لدى لدي
اللي ايه إيه كام ازاي إزاي امتى إمتى فين ده دي دول عشان علشان لو لما ممكن
عايز عاوز عايزه بقى بس كده كدا يعني طيب لي ليا عليا
كم كيف اشرح اقدر أقدر يحدث ماذا تاني جوه معنى معني هل
"""

# --------------------------------------------------------------------------
# Small domain synonym map used for (optional) query expansion
# key = phrase typed by students, value = words that appear in the bylaw
# --------------------------------------------------------------------------
DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "gpa": ["المعدل", "التراكمي"],
    "cgpa": ["المعدل", "التراكمي"],
    "رسوب": ["رسب", "راسب"],
    "يرسب": ["رسب", "راسب"],
    "انذار": ["إنذار", "أكاديمي"],
    "اندار": ["إنذار", "أكاديمي"],
    "غياب": ["حضور", "حرمان"],
    "حضور": ["غياب", "حرمان"],
    "ترم": ["فصل", "دراسي"],
    "سمستر": ["فصل", "دراسي"],
    "مادة": ["مقرر", "ساعات", "معتمدة"],
    "ماده": ["مقرر", "ساعات", "معتمدة"],
    "مواد": ["مقررات", "ساعات", "معتمدة"],
    "اسجل": ["تسجيل", "ساعات", "معتمدة", "أقصى"],
    "سجل": ["تسجيل", "ساعات", "معتمدة", "أقصى"],
    "اسجله": ["تسجيل", "ساعات", "معتمدة", "أقصى"],
    "جبت": ["حصل", "معدل"],
    "تحويل": ["نقل"],
    "امتحان": ["امتحانات", "اختبار"],
    "عقوبه": ["تأديب", "مخالفة"],
    "عقوبة": ["تأديب", "مخالفة"],
    "كارنيه": ["بطاقة"],
    "اجازه": ["إيقاف", "قيد"],
    "اعتذار": ["انسحاب", "حذف"],
}


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclass
class PreprocessConfig:
    clean_noise: bool = True
    repair_split_words: bool = True
    fix_font_errors: bool = True
    normalize_digits: bool = True
    remove_diacritics: bool = True
    remove_tatweel: bool = True
    normalize_chars: bool = True
    remove_stopwords: bool = True
    stemmer: str = "light"          # "none" | "light" | "isri"
    expand_synonyms: bool = False   # query-side only

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Individual steps
# --------------------------------------------------------------------------
def clean_noise(text: str) -> str:
    """Drop invisible chars; move punctuation that the PDF put at the start of
    a right-to-left line back to its end ('.نص' -> 'نص.')."""
    text = _INVISIBLE.sub("", text)
    fixed = []
    for line in text.splitlines():
        line = line.strip()
        m = _LEADING_PUNCT.match(line)
        if m and not re.fullmatch(r"[.:؛،؟!\-–]+", line):
            line = f"{m.group(2)}{m.group(1)}"
        fixed.append(line)
    text = "\n".join(fixed)
    return re.sub(r"[ \t]+", " ", text).strip()


# --------------------------------------------------------------------------
# Font-encoding errors: in this PDF some "ز" glyphs are extracted as "ر"
# (e.g. "يجور" instead of "يجوز"). Corrections below were derived from the
# corpus itself: each wrong form is frequent while its correct form is rare.
# --------------------------------------------------------------------------
_ZAY_FIXES = {
    "يجور": "يجوز", "توريع": "توزيع", "توريعها": "توزيعها", "مورعة": "موزعة",
    "خواررميات": "خوارزميات", "اللارمة": "اللازمة", "اللارم": "اللازم",
    "لارمة": "لازمة", "ريادة": "زيادة", "رمن": "زمن", "المتوارية": "المتوازية",
    "متوارية": "متوازية", "اجتيار": "اجتياز", "اجتياره": "اجتيازه",
    "إجتياره": "إجتيازه", "إجتيار": "إجتياز", "ممتار": "ممتاز", "تجاور": "تجاوز",
    "الإراحة": "الإزاحة", "الجهار": "الجهاز", "تجاورها": "تجاوزها",
    "اجتار": "اجتاز", "اجتارها": "اجتازها", "إنجاره": "إنجازه", "إنجار": "إنجاز",
    "إنجارها": "إنجازها", "اجتارا": "اجتازا",
}
_ZAY_PREFIX = r"(?:(?:و|ف|ب|ل|ك)?(?:ال)?)"
_ZAY_RE = re.compile(
    r"(?<![\u0621-\u064A])(" + _ZAY_PREFIX + r")(" +
    "|".join(sorted(map(re.escape, _ZAY_FIXES), key=len, reverse=True)) +
    r")(?![\u0621-\u064A])"
)


def fix_font_errors(text: str) -> str:
    """Repair 'ز' that the PDF font extracted as 'ر' (dictionary based)."""
    return _ZAY_RE.sub(lambda m: m.group(1) + _ZAY_FIXES[m.group(2)], text)


def repair_split_words(text: str) -> str:
    """Re-join Arabic words that the PDF font split into two text runs.
    Examples: 'ال هيكل' -> 'الهيكل', 'الإ سماعيلية' -> 'الإسماعيلية',
    'ي غطي' -> 'يغطي', 'الجديد ة' -> 'الجديدة'."""
    text = re.sub(r"(?<![\u0621-\u064A])ال[ \t]+(?=[\u0621-\u064A])", "ال", text)
    text = re.sub(r"(?<![\u0621-\u064A])(ال[أإآ])[ \t]+(?=[\u0621-\u064A])", r"\1", text)
    text = re.sub(r"(?<![\u0621-\u064A])ي[ \t]+(?=[\u0621-\u064A]{2,})", "ي", text)
    text = re.sub(r"(?<=[\u0621-\u064A])[ \t]+ة(?![\u0621-\u064A])", "ة", text)
    return text


def normalize_digits(text: str) -> str:
    return text.translate(_AR_DIGITS)


def remove_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text)


def remove_tatweel(text: str) -> str:
    return text.replace(_TATWEEL, "")


def normalize_chars(text: str) -> str:
    """Orthographic normalisation (standard in Arabic IR)."""
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


# stop-words are normalised with the same function so they match the tokens
def _build_stopwords() -> frozenset:
    words = set()
    for w in _STOPWORDS_RAW.split():
        words.add(normalize_chars(remove_diacritics(w)))
    return frozenset(words)


STOPWORDS = _build_stopwords()


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# --- light stemmer (Larkey-style light10, adapted to normalised text) -------
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و")
_SUFFIXES = ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي")


def light_stem(token: str) -> str:
    if not re.match(r"[\u0621-\u064A]+$", token) or len(token) <= 3:
        return token
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 3:
            token = token[len(p):]
            break
    for s in _SUFFIXES:
        if token.endswith(s) and len(token) - len(s) >= 3:
            token = token[: -len(s)]
            break
    return token


_isri = None


def isri_stem(token: str) -> str:
    """Root-based stemmer from NLTK (optional, more aggressive)."""
    global _isri
    if _isri is None:
        from nltk.stem.isri import ISRIStemmer
        _isri = ISRIStemmer()
    return _isri.stem(token) if re.match(r"[\u0621-\u064A]+$", token) else token


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class ArabicPreprocessor:
    """Callable pipeline: text -> list of processed tokens."""

    def __init__(self, config: PreprocessConfig | None = None):
        self.cfg = config or PreprocessConfig()

    # -- text level (before tokenisation) ---------------------------------
    def clean(self, text: str) -> str:
        c = self.cfg
        if c.clean_noise:
            text = clean_noise(text)
        if c.repair_split_words:
            text = repair_split_words(text)
        if c.fix_font_errors:
            text = fix_font_errors(text)
        if c.normalize_digits:
            text = normalize_digits(text)
        if c.remove_diacritics:
            text = remove_diacritics(text)
        if c.remove_tatweel:
            text = remove_tatweel(text)
        if c.normalize_chars:
            text = normalize_chars(text)
        return text

    # -- token level ------------------------------------------------------
    def tokens(self, text: str, is_query: bool = False) -> List[str]:
        toks = self._base_tokens(text)
        if is_query and self.cfg.expand_synonyms:
            toks = toks + self.expand_tokens(toks)
        return toks

    def _base_tokens(self, text: str) -> List[str]:
        c = self.cfg
        toks = tokenize(self.clean(text))
        if c.remove_stopwords:
            toks = remove_stopwords(toks)
        if c.stemmer == "light":
            toks = [light_stem(t) for t in toks]
        elif c.stemmer == "isri":
            toks = [isri_stem(t) for t in toks]
        if c.remove_stopwords and c.stemmer != "none":
            toks = [t for t in toks if t not in STOPWORDS]   # e.g. "وايه" -> "ايه"
        return toks

    __call__ = tokens

    # -- query expansion (applied AFTER stemming so "الغياب" matches "غياب") -
    def expand_tokens(self, toks: List[str]) -> List[str]:
        if not hasattr(self, "_syn"):
            self._syn: Dict[str, List[str]] = {}
            for key, vals in DOMAIN_SYNONYMS.items():
                k = self._base_tokens(key)
                if k:
                    self._syn[k[0]] = [t for v in vals for t in self._base_tokens(v)]
        extra: List[str] = []
        for t in toks:
            extra.extend(self._syn.get(t, []))
        return [e for e in dict.fromkeys(extra) if e not in toks]

    # -- for demos: show the output of each step ----------------------------
    def explain(self, text: str) -> Dict[str, object]:
        c = self.cfg
        steps: Dict[str, object] = {"0. النص الأصلي": text}
        cur = text
        if c.clean_noise:
            cur = clean_noise(cur); steps["1. تنظيف الشوائب"] = cur
        if c.repair_split_words:
            cur = repair_split_words(cur); steps["2. إصلاح الكلمات المقطعة"] = cur
        if c.fix_font_errors:
            cur = fix_font_errors(cur); steps["2b. إصلاح أخطاء الخط (ر ← ز)"] = cur
        if c.normalize_digits:
            cur = normalize_digits(cur); steps["3. توحيد الأرقام"] = cur
        if c.remove_diacritics:
            cur = remove_diacritics(cur); steps["4. حذف التشكيل"] = cur
        if c.remove_tatweel:
            cur = remove_tatweel(cur); steps["5. حذف التطويل"] = cur
        if c.normalize_chars:
            cur = normalize_chars(cur); steps["6. توحيد الحروف"] = cur
        toks = tokenize(cur); steps["7. Tokenization"] = toks
        if c.remove_stopwords:
            toks = remove_stopwords(toks); steps["8. حذف Stop-words"] = toks
        if c.stemmer == "light":
            toks = [light_stem(t) for t in toks]; steps["9. Light Stemming"] = toks
        elif c.stemmer == "isri":
            toks = [isri_stem(t) for t in toks]; steps["9. ISRI Stemming"] = toks
        return steps


# Ready-made configs used in the experiments ---------------------------------
CONFIGS: Dict[str, PreprocessConfig] = {
    "A0 tokenization only": PreprocessConfig(
        normalize_digits=False, remove_diacritics=False, remove_tatweel=False,
        normalize_chars=False, remove_stopwords=False, stemmer="none"),
    "A1 + normalization": PreprocessConfig(remove_stopwords=False, stemmer="none"),
    "A2 + stop-words": PreprocessConfig(stemmer="none"),
    "A3 + light stemming": PreprocessConfig(stemmer="light"),
    "A4 + ISRI stemming": PreprocessConfig(stemmer="isri"),
    "A5 + light stem + query expansion": PreprocessConfig(stemmer="light", expand_synonyms=True),
    "A6 + ISRI stem + query expansion": PreprocessConfig(stemmer="isri", expand_synonyms=True),
}
DEFAULT_CONFIG = "A6 + ISRI stem + query expansion"

if __name__ == "__main__":
    pp = ArabicPreprocessor(CONFIGS[DEFAULT_CONFIG])
    s = "ال هيكل التنظيمي والتعريفات: يُحَدَّد المعدل التراكمي للطالـــب في الفصل الدراسي ١٥ أسبوعاً."
    for k, v in pp.explain(s).items():
        print(k, "->", v)
