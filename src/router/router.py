"""Router ý định: luật -> embedding -> đường lui critique. CPU, không dùng LLM."""
import json, re, hashlib, unicodedata
from pathlib import Path
import joblib, numpy as np

ROOT = Path(__file__).resolve().parents[2]
RULES_SHA = "73a69d2060db7a63"            # mã băm của luật đã khóa

def norm(s):
    """Chữ thường, bỏ dấu (đ -> d), gộp khoảng trắng."""
    s = unicodedata.normalize("NFD", str(s).lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s).strip()

# Nạp luật và kiểm tra không bị sửa
_raw = json.load(open(ROOT / "configs" / "rules_frozen.json", encoding="utf-8"))
_sha = hashlib.sha256(json.dumps(_raw, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
assert _sha == RULES_SHA, f"Luật đã bị thay đổi ({_sha})"
_R = {k: [(n, re.compile(p)) for n, p in v] for k, v in _raw.items() if k != "MEAS_Q"}
_MEAS_Q = re.compile(_raw["MEAS_Q"])

def _hit(rules, t):
    for name, p in rules:
        if p.search(t): return name

def rule_route(text):
    """Trả (nhãn, tên luật) hoặc (None, None) nếu không chắc."""
    t = norm(text)
    if not t: return None, None
    if (n := _hit(_R["CRIT"], t)): return "critique", n
    if not _MEAS_Q.search(t) and (n := _hit(_R["CRIT_WEAK"], t)): return "critique", n
    if (n := _hit(_R["OOS"], t)): return "out_of_scope", n
    m, s = _hit(_R["MEAS"], t), _hit(_R["SUBJ"], t)
    if m and s: return None, None          # mơ hồ -> nhường embedding
    if m: return "measure", m
    if s: return "subject", s
    return None, None

# Tầng embedding: nạp model lười (chỉ khi cần)
_M = joblib.load(ROOT / "models" / "router" / "router_lr.joblib")
_st = None

def emb_route(text):
    """Trả (nhãn, xác suất top1, margin top1-top2)."""
    global _st
    if _st is None:
        from sentence_transformers import SentenceTransformer
        _st = SentenceTransformer(_M["model_name"], device="cpu")
    x = _st.encode([_M["prefix"] + str(text)], normalize_embeddings=True, show_progress_bar=False)
    p = _M["clf"].predict_proba(x)[0]
    o = np.argsort(-p)
    return _M["labels"][o[0]], float(p[o[0]]), float(p[o[0]] - p[o[1]])

def route(text, use_rule=True, use_emb=True, th=None):
    """Trả dict {label, layer: rule|embedding|fallback|empty, confidence, reason}."""
    th = _M["th"] if th is None else th
    if not str(text).strip():
        return dict(label="critique", layer="empty", confidence=1.0, reason="câu rỗng")
    if use_rule:
        l, rn = rule_route(text)
        if l: return dict(label=l, layer="rule", confidence=1.0, reason=rn)
    if use_emb:
        l, c, m = emb_route(text)
        if m >= th: return dict(label=l, layer="embedding", confidence=round(c, 3), reason=f"margin={m:.3f}")
    return dict(label="critique", layer="fallback", confidence=0.0, reason="không chắc -> critique")
