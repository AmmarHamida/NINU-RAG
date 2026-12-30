import re
from arabic_preprocess import fix_font_errors, remove_diacritics, remove_tatweel, normalize_chars, normalize_digits

def norm_match(t: str) -> str:
    """Normalisation used ONLY to compare gold phrases / answer keys with text."""
    t = normalize_digits(normalize_chars(remove_tatweel(remove_diacritics(fix_font_errors(t)))))
    t = re.sub(r"[\"'“”«»()\[\]{}.,;:،؛؟!\-–—_*/\\|%]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()
