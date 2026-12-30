# -*- coding: utf-8 -*-
"""
نينو AI (NINU AI) – مساعد اللائحة الداخلية – كلية الهندسة، جامعة الإسماعيلية الجديدة الأهلية
Arabic RAG chatbot over the faculty bylaw (credit-hours system, 2024).

Run:  streamlit run app.py
"""
import base64
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402  (re-import is harmless; secrets must load before the LLM client)

_SECRET_KEYS = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                "GROQ_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY", "LLM_BASE_URL",
                "LLM_PROVIDER", "LLM_MODEL", "APP_PASSWORD", "MAX_QUESTIONS"]
try:                                   # Streamlit Cloud "Secrets" -> environment variables
    for _k in _SECRET_KEYS:
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:                      # no secrets file when running locally: that's fine
    pass

from answerer import Answerer, get_curriculum                     # noqa: E402
from llm import get_client                                       # noqa: E402
from arabic_preprocess import (ArabicPreprocessor, CONFIGS, DEFAULT_CONFIG,  # noqa: E402
                               PreprocessConfig)
from chunker import build_chunks, load_chunks, save_chunks      # noqa: E402
from pdf_extract import extract_pages                            # noqa: E402
from dense_retriever import DenseRetriever                            # noqa: E402

LOGO = ROOT / "assets" / "logo_faculty.png"
LOGO_WHITE = ROOT / "assets" / "logo_faculty_white.png"
NINU = ROOT / "assets" / "ninu_logo.png"
NINU_ICON = ROOT / "assets" / "ninu_icon.png"
PDF = ROOT / "data" / "bylaw.pdf"
CHUNKS = ROOT / "data" / "chunks.json"

st.set_page_config(page_title="نينو AI | NINU AI – مساعد طلبة الهندسة", page_icon=str(NINU_ICON),
                   layout="centered", initial_sidebar_state="collapsed")


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


# --------------------------------------------------------------------------
# Styling – white canvas, navy + gold accents, soft shadows, RTL
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');
/* ===== NINU AI design tokens (contrast ratios verified against WCAG 2.2 AA) ===== */
:root{
  --primary:#26384D; --primary-dark:#17243B;
  --primary-tint:#EEF1F4; --mint:#B18A4A; --mint-tint:#F7F1E7; --mint-ink:#755A31; --sun:#B18A4A;
  --bg:#F7F8FA; --surface:#FFFFFF; --ink:#17243B; --muted:#657184;
  --line:#E4E8ED; --danger:#B42318; --radius:16px;
}
html, body, .stApp, [class*="css"] { font-family:'Cairo','Segoe UI',Tahoma,sans-serif !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background:var(--bg) !important; color:var(--ink); }
.stApp, .block-container, [data-testid="stSidebar"] { direction:rtl; text-align:right; }
.block-container { max-width:760px; padding-top:1rem; padding-bottom:6.5rem; }
h1,h2,h3,h4,p,li,label,span,div { color:var(--ink); }
p, li { line-height:1.9; font-size:1rem; }
header[data-testid="stHeader"] { height:0; }
#MainMenu, footer { visibility:hidden; }
::selection { background:var(--primary-tint); }

/* NINU AI — restrained typographic wordmark */
.ninu-header { display:flex; align-items:center; justify-content:center; padding:14px 0 18px; }
.ninu-title { margin:0; font-family:'Segoe UI',Arial,sans-serif; font-size:1.72rem; font-weight:750; color:#17243B; line-height:1; letter-spacing:1.4px; }
.ninu-title span { color:#B18A4A; font-weight:500; letter-spacing:2.2px; margin-left:5px; }
.ninu-rule { height:1px; background:var(--line); margin:0 0 16px 0; }

/* admin sidebar only */
[data-testid="stSidebar"] { background:var(--surface) !important; border-left:1px solid var(--line); }
.side-brand { display:flex; align-items:center; gap:10px; padding:6px 2px 10px 2px; }
.side-brand img { width:40px; height:40px; border-radius:10px; }
.side-brand b { display:block; font-size:1.2rem; color:var(--ink); font-weight:800; line-height:1.2; }
.side-brand span { font-size:.78rem; color:var(--muted); }

/* chat */
[data-testid="stChatMessage"] { background:var(--surface); border:1px solid var(--line); border-radius:var(--radius); padding:12px 16px; margin-bottom:10px; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background:var(--primary-tint); border-color:var(--primary-tint); }
[data-testid="stChatMessage"] p { margin-bottom:.35rem; }
[data-testid="stChatInput"] { background:transparent; }
[data-testid="stChatInput"] textarea { direction:rtl; text-align:right; font-family:'Cairo',sans-serif; font-size:1rem; }
[data-testid="stChatInput"] > div { border:1.5px solid var(--line) !important; border-radius:16px !important; background:var(--surface) !important; }
[data-testid="stChatInput"] > div:focus-within { border-color:var(--primary-dark) !important; }
[data-testid="stChatInputSubmitButton"] { background:var(--primary) !important; color:#fff !important; border-radius:12px !important; min-width:40px; min-height:40px; }
[data-testid="stChatInputSubmitButton"]:hover { background:var(--primary-dark) !important; }
[data-testid="stChatInputSubmitButton"] svg { fill:#fff !important; }

/* chips, cards */
.chip { display:inline-block; background:var(--mint-tint); color:var(--mint-ink); border:1px solid #BFEAE4; border-radius:999px; padding:1px 12px; margin:3px 0 3px 8px; font-size:.82rem; font-weight:600; }
.tok  { display:inline-block; background:var(--bg); border:1px solid var(--line); border-radius:8px; padding:1px 10px; margin:3px 0 3px 6px; font-size:.9rem; }
.note { background:var(--primary-tint); border:1px solid #CBD5FF; border-radius:12px; padding:10px 14px; }
.passage { border:1px solid var(--line); border-radius:12px; padding:10px 14px; margin:8px 0; background:var(--surface); }
.passage .meta { color:var(--muted); font-size:.82rem; margin-bottom:4px; }
.bar { height:5px; background:var(--line); border-radius:6px; overflow:hidden; margin:6px 0 2px 0; }
.bar > span { display:block; height:100%; background:var(--mint); border-radius:6px; }
.evi { border-right:3px solid var(--primary); padding:2px 12px; margin:8px 0; }
.small { color:var(--muted); font-size:.85rem; }
.ninu-foot { text-align:center; margin-top:20px; }

/* controls (>= 44px touch targets) */
.stButton > button, [data-testid="stPopover"] > button { background:var(--surface); color:var(--ink); border:1px solid var(--line); border-radius:14px; min-height:44px;
                     padding:.45rem .9rem; font-family:'Cairo',sans-serif; transition:background .15s, border-color .15s; width:100%; }
.stButton > button p, [data-testid="stPopover"] > button p { color:inherit; margin:0; }
.stButton > button:hover, [data-testid="stPopover"] > button:hover { border-color:var(--primary-dark); color:var(--primary-dark); background:var(--primary-tint); }
[data-testid="stExpander"] { border:1px solid var(--line) !important; border-radius:14px !important; background:var(--surface); }
[data-testid="stExpander"] summary { direction:rtl; }
.stCheckbox, .stRadio, .stSelectbox, .stTextInput, .stTextArea { direction:rtl; }
textarea, input { background:var(--surface) !important; color:var(--ink) !important; font-size:1rem !important; }
hr { border-color:var(--line); }

/* accessibility */
:focus-visible { outline:3px solid var(--primary-dark) !important; outline-offset:2px !important; }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; animation:none !important; scroll-behavior:auto !important; } }
@media (max-width:520px) {
  .ninu-title { font-size:1.45rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data / model loading (cached)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="جاري تجهيز اللائحة...")
def load_system():
    force_rebuild = os.environ.get("NINU_REBUILD_CHUNKS", "0") == "1"
    if force_rebuild or not CHUNKS.exists():
        pages = [{"page": p.number, "text": p.text} for p in extract_pages(str(PDF))]
        save_chunks(build_chunks(pages), str(CHUNKS))
    chunks = load_chunks(str(CHUNKS))
    retriever = DenseRetriever(chunks, CONFIGS[DEFAULT_CONFIG])
    return chunks, retriever


@st.cache_data(show_spinner=False)
def render_pdf_page(page_no: int) -> bytes:
    import pymupdf
    doc = pymupdf.open(str(PDF))
    pix = doc[page_no - 1].get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6))
    return pix.tobytes("png")


chunks, retriever = load_system()
answerer = Answerer(retriever, top_k=8)
CURR = get_curriculum()
LLM = get_client()
MAX_Q = int(os.environ.get("MAX_QUESTIONS", "40"))


# --------------------------------------------------------------------------
# Sidebar – only the assistant (add ?admin=1 to the URL to reveal the lab / evaluation pages)
# --------------------------------------------------------------------------
ADMIN = st.query_params.get("admin") == "1"
EXAMPLES = [
    "كم نسبة الحضور المطلوبة ومتى يتم حرماني؟",
    "إمتى أقدر أنسحب من مقرر من غير ما أرسب؟",
    "لو معدلي 2.5 أسجل كام ساعة؟",
    "ما شروط التخرج؟",
]
page, top_k, use_llm, student = "المساعد", 8, bool(LLM), None

if not ADMIN:   # student-facing build: one chat screen, no sidebar at all
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],"
                "[data-testid='collapsedControl']{display:none !important}</style>", unsafe_allow_html=True)

BRAND_HTML = ("<div class='ninu-header'><h1 class='ninu-title' lang='en' dir='ltr'>"
              "NINU <span>AI</span></h1></div>")

# optional access gate: set APP_PASSWORD in secrets to protect the public link
_pw = os.environ.get("APP_PASSWORD")
if _pw and not st.session_state.get("auth_ok"):
    st.markdown(BRAND_HTML + "<div class='ninu-rule'></div>", unsafe_allow_html=True)
    entered = st.text_input("كلمة المرور", type="password")
    if entered and entered == _pw:
        st.session_state["auth_ok"] = True
        st.rerun()
    elif entered:
        st.error("كلمة المرور غير صحيحة")
    st.stop()

# Minimal student interface: brand, conversation, and one question bar.
st.markdown(BRAND_HTML + "<div class='ninu-rule'></div>", unsafe_allow_html=True)

if ADMIN:       # lab / evaluation pages live only behind ?admin=1
    with st.sidebar:
        st.markdown(f"<div class='side-brand'><img src='data:image/png;base64,{b64(NINU)}' alt=''>"
                    "<div><b>نينو AI</b><span>وضع المطوّر</span></div></div>", unsafe_allow_html=True)
        page = st.radio("الصفحة", ["المساعد", "خطة الدراسة", "مراحل المعالجة اللغوية", "التقييم والنتائج"],
                        label_visibility="collapsed")
        top_k = st.slider("عدد المقاطع المسترجعة", 5, 12, 8)
        if LLM:
            use_llm = st.checkbox("ردود ودّية بالذكاء الاصطناعي", value=True)
            st.markdown(f"<p class='small'>النموذج: {html.escape(LLM.label)}</p>", unsafe_allow_html=True)

# screen-reader support: language, labels, and a polite live region that reads new answers aloud
A11Y_JS = """<script>
(function(){
  try {
    var P = window.parent, D = P.document;
    if (P.__ninuA11y) return; P.__ninuA11y = true;
    var s = D.createElement('script');
    s.textContent = '(' + function(){
      var d = document, seen = -1;
      d.documentElement.setAttribute('lang','ar');
      var live = d.createElement('div'); live.id = 'ninu-live';
      live.setAttribute('role','status'); live.setAttribute('aria-live','polite'); live.setAttribute('aria-atomic','true');
      live.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap';
      d.body.appendChild(live);
      function apply(){
        var ta = d.querySelector('[data-testid="stChatInput"] textarea');
        if (ta) ta.setAttribute('aria-label','اكتب سؤالك لنينو AI');
        var send = d.querySelector('[data-testid="stChatInputSubmitButton"]');
        if (send) send.setAttribute('aria-label','إرسال السؤال');
        var msgs = d.querySelectorAll('[data-testid="stChatMessage"]');
        msgs.forEach(function(m){
          var u = !!m.querySelector('[data-testid="stChatMessageAvatarUser"]');
          m.setAttribute('role','article'); m.setAttribute('aria-label', u ? 'رسالتك' : 'رد نينو AI');
        });
        if (seen === -1) { seen = msgs.length; return; }
        if (msgs.length > seen) {
          var last = msgs[msgs.length-1];
          if (!last.querySelector('[data-testid="stChatMessageAvatarUser"]')) live.textContent = 'رد نينو AI: ' + (last.innerText||'').slice(0,400);
          seen = msgs.length;
        }
      }
      new MutationObserver(function(){ window.requestAnimationFrame(apply); }).observe(d.body,{childList:true,subtree:true});
      apply();
    } + ')()';
    D.head.appendChild(s);
  } catch(e) {}
})();
</script>"""
components.html(A11Y_JS, height=0)


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def chip(text: str) -> str:
    return f"<span class='chip'>{html.escape(text)}</span>"


def render_answer(ans, key: str):
    """Show only the final answer to keep the student experience distraction-free."""
    st.markdown(ans.text)


def _history():
    """Previous turns as plain text, for follow-up questions."""
    out = []
    for m in st.session_state.messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        else:
            out.append({"role": "assistant", "content": m["answer"].text})
    return out


def ask(question: str):
    n_user = sum(m["role"] == "user" for m in st.session_state.messages)
    if n_user >= MAX_Q:
        st.session_state.messages.append({"role": "user", "content": question})
        from answerer import Answer
        st.session_state.messages.append({"role": "assistant", "answer": Answer(
            "وصلت للحد الأقصى من الأسئلة في الجلسة دي. اضغط «محادثة جديدة» وكمّل.", [], False, "limit")})
        return
    hist = _history()
    st.session_state.messages.append({"role": "user", "content": question})
    ans = Answerer(retriever, top_k=top_k).answer(question, use_llm=use_llm, history=hist, student=student)
    st.session_state.messages.append({"role": "assistant", "answer": ans})


# --------------------------------------------------------------------------
# Page 1 – chat
# --------------------------------------------------------------------------
if page == "المساعد":
    st.session_state.setdefault("messages", [])
    for i, m in enumerate(st.session_state.messages):
        if m["role"] == "user":
            with st.chat_message("user"):
                st.markdown(html.escape(m["content"]))
        else:
            with st.chat_message("assistant"):
                render_answer(m["answer"], key=str(i))

    if q := st.chat_input("اكتب سؤالك هنا..."):
        ask(q)
        st.rerun()


# --------------------------------------------------------------------------
# Page – study plan
# --------------------------------------------------------------------------
elif page == "خطة الدراسة":
    st.subheader("خطة الدراسة – " + (CURR.program if CURR else ""))
    if not CURR:
        st.info("ملف الخطة غير موجود.")
    else:
        st.markdown("<p class='small'>المستويات والفصول والمتطلبات السابقة مأخوذة من جدول الخطة المرفق. "
                    "الصف الأول في كل مستوى = الفصل الأول (خريف) والثاني = الفصل الثاني (ربيع) — هذا افتراض. "
                    "الألوان تعني نوع المقرر.</p>", unsafe_allow_html=True)
        PAL = {"faculty": "#FDECEC", "university": "#FFF6DA", "core": "#E6F6EA", "specialization": "#E5F1FD",
               "elective1": "#F5E8FB", "advanced": "#F0E8E4", "project": "#E9DFDA"}
        legend = {"faculty": "كلية / علوم أساسية", "university": "جامعة", "core": "أساسي حاسب/AI",
                  "specialization": "تخصص", "elective1": "اختياري (1)", "advanced": "تخصص متقدم", "project": "مشروع"}
        st.markdown("".join(f"<span class='tok' style='background:{PAL[k]}'>{v}</span>" for k, v in legend.items()),
                    unsafe_allow_html=True)
        done_set = set(student["completed"]) if student else set()
        for lv in range(5):
            st.markdown(f"#### المستوى {lv}")
            cols = st.columns(2)
            for sem in (1, 2):
                with cols[sem - 1]:
                    cs = [c for c in CURR.courses.values() if c["level"] == lv and c["semester"] == sem]
                    st.markdown(f"<p class='small'>الفصل {'الأول' if sem == 1 else 'الثاني'} · {sum(c['hours'] for c in cs)} ساعة</p>",
                                unsafe_allow_html=True)
                    for c in cs:
                        pre = ("<br><span class='small'>يتطلب: " + html.escape("، ".join(c["prerequisites"])) + "</span>") if c["prerequisites"] else ""
                        tick = " ✓" if c["id"] in done_set else ""
                        st.markdown(f"<div class='passage' style='background:{PAL[c['category']]};margin:4px 0;padding:6px 10px'>"
                                    f"<b>{html.escape(c['name'])}</b>{tick} · {c['hours']} س<br>"
                                    f"<span class='small'>{html.escape(c['ar'])}</span>{pre}</div>", unsafe_allow_html=True)
        st.markdown(f"<p class='small'>إجمالي الساعات في الخطة: {sum(c['hours'] for c in CURR.courses.values())} "
                    "(بافتراض ساعتين لـ Elective University (2) لأنها بلا رقم في الجدول).</p>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Page 2 – NLP preprocessing lab
# --------------------------------------------------------------------------
elif page == "مراحل المعالجة اللغوية":
    st.subheader("مختبر المعالجة اللغوية (NLP Preprocessing)")
    st.markdown("<p class='small'>اكتب أي جملة وشاهد ناتج كل خطوة من خطوات الـ pipeline، "
                "ويمكنك تشغيل أو إيقاف أي خطوة.</p>", unsafe_allow_html=True)
    text = st.text_area("النص", "إيه نسبه الغياب اللّي بتحرِم الطالـــب من الامتحان في الفصل الدراسي؟ GPA ٢,٠", height=90)
    c1, c2 = st.columns(2)
    with c1:
        f_clean = st.checkbox("تنظيف الشوائب", True)
        f_split = st.checkbox("إصلاح الكلمات المقطعة", True)
        f_font = st.checkbox("إصلاح أخطاء الخط (ر ← ز)", True)
        f_dig = st.checkbox("توحيد الأرقام", True)
        f_dia = st.checkbox("حذف التشكيل", True)
    with c2:
        f_tat = st.checkbox("حذف التطويل", True)
        f_norm = st.checkbox("توحيد الحروف (أ إ آ ← ا ، ى ← ي ، ة ← ه)", True)
        f_stop = st.checkbox("حذف Stop-words", True)
        stem = st.selectbox("Stemming", ["isri", "light", "none"], index=0)
        f_exp = st.checkbox("توسيع الاستعلام بمرادفات اللائحة", True)
    cfg = PreprocessConfig(f_clean, f_split, f_font, f_dig, f_dia, f_tat, f_norm, f_stop, stem, f_exp)
    pp = ArabicPreprocessor(cfg)
    steps = pp.explain(text)
    for name, val in steps.items():
        st.markdown(f"**{name}**")
        if isinstance(val, list):
            st.markdown("".join(f"<span class='tok'>{html.escape(t)}</span>" for t in val) or "—",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='passage'>{html.escape(str(val))}</div>", unsafe_allow_html=True)
    if f_exp:
        base = pp.tokens(text)
        extra = pp.expand_tokens(base)
        st.markdown("**10. إضافة مرادفات (Query Expansion)**")
        st.markdown("".join(f"<span class='tok'>{html.escape(t)}</span>" for t in base + extra),
                    unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Page 3 – evaluation results
# --------------------------------------------------------------------------
else:
    st.subheader("التقييم والنتائج")
    res = ROOT / "results"
    files = {
        "تأثير كل خطوة من خطوات المعالجة (BM25)": "ablation_preprocessing.csv",
        "مقارنة طرق الاسترجاع": "retriever_comparison.csv",
        "تأثير إصلاح استخراج النص من الـ PDF": "extraction_repair.csv",
    }
    if not (res / "ablation_preprocessing.csv").exists():
        st.info("شغّل `python run_experiments.py` لتوليد النتائج.")
    else:
        for title, fn in files.items():
            df = pd.read_csv(res / fn, index_col=0)
            st.markdown(f"**{title}**")
            st.dataframe(df.style.format("{:.3f}", subset=[c for c in df.columns if c != "#chunks"])
                         .highlight_max(axis=0, color="#EDF4FB"), width="stretch")
            st.bar_chart(df[["Hit@5", "MRR"]], height=220)
        summ = json.loads((res / "summary.json").read_text(encoding="utf-8"))
        st.markdown("**جودة الإجابة والامتناع عن الإجابة**")
        st.json(summ["answer_level"])
        st.markdown(f"<p class='small'>مجموعة التقييم: {summ['n_answerable']} سؤال له إجابة في اللائحة + "
                    f"{summ['n_oos']} أسئلة خارج النطاق.</p>", unsafe_allow_html=True)
