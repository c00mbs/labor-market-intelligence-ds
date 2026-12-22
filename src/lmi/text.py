"""Text normalization primitives, implemented from scratch (stdlib only)."""
from __future__ import annotations
import math, re, unicodedata
from collections import Counter

STOPWORDS = frozenset("""
a an and are as at be by for from has have in is it its of on or that the to was were will with
you your we our they their this these those who what when where which while can could should would
work working team role job position candidate experience years year required requirements skills
ability strong excellent good great including include includes preferred plus etc within across
""".split())

_TOKEN = re.compile(r"[a-z][a-z0-9+#.-]*[a-z0-9+#]|[a-z]|\d+(?:\.\d+)?")
_WS = re.compile(r"\s+")
_COMPANY_SUFFIX = re.compile(r"\b(inc|llc|ltd|corp|corporation|company|co|group|holdings|plc|gmbh)\b\.?")

def strip_accents(text: str) -> str:
    if text.isascii():
        return text
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))

def normalize_text(text: str) -> str:
    text = strip_accents(text or "").lower().replace("&", " and ").replace("/", " ")
    return _WS.sub(" ", text).strip()

def tokenize(text: str, *, remove_stopwords: bool = True, min_len: int = 2) -> list[str]:
    tokens = _TOKEN.findall(normalize_text(text))
    out = []
    for tok in tokens:
        tok = tok.strip(".-")
        if len(tok) < min_len and tok not in {"r", "c"}:
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        out.append(tok)
    return out

def ngrams(tokens: list[str], n: int) -> list[str]:
    if n <= 1:
        return list(tokens)
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def all_ngrams(tokens: list[str], max_n: int = 2) -> list[str]:
    out: list[str] = []
    for n in range(1, max_n+1):
        out.extend(ngrams(tokens, n))
    return out

def normalize_company(name: str) -> str:
    name = normalize_text(name)
    name = _COMPANY_SUFFIX.sub("", name)
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    return _WS.sub(" ", name).strip()

_TITLE_ALIASES = {
    "sr": "senior", "snr": "senior", "jr": "junior", "mgr": "manager",
    "eng": "engineer", "dev": "developer", "ds": "data scientist",
    "ml": "machine learning", "ai": "artificial intelligence",
    "ops": "operations", "assoc": "associate", "asst": "assistant",
    "vp": "vice president", "dir": "director",
}
def normalize_title(title: str) -> str:
    toks = tokenize(title, remove_stopwords=False, min_len=1)
    expanded: list[str] = []
    for tok in toks:
        expanded.extend(_TITLE_ALIASES.get(tok, tok).split())
    return " ".join(expanded)

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def cosine_counts(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b.get(k, 0) for k in a)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]

def edit_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b), 1)

def char_ngrams(text: str, n: int = 3) -> set[str]:
    text = f"  {normalize_text(text)}  "
    return {text[i:i+n] for i in range(max(0, len(text)-n+1))}
