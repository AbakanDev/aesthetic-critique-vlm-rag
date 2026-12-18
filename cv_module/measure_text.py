"""Nhánh số đo: câu hỏi (đã norm: thường, bỏ dấu) -> số đo cần trả -> câu trả lời vi/en.
Trả lời MÔ TẢ TRUNG TÍNH, không phán xét tốt/xấu."""

# Thứ tự quan trọng: cụ thể trước ("chay sang" phải bắt trước "sang")
KEYWORDS = [
    ("highlight_clip_pct", r"chay sang|blown|clip|highlight|overexpos"),
    ("shadow_clip_pct",    r"mat chi tiet.*(toi|bong)|shadow|crushed|underexpos|den hoan toan"),
    ("rms_contrast",       r"tuong phan|contrast"),
    ("mean_sat",           r"bao hoa|saturat|ruc|vivid"),
    ("noise_sigma",        r"(?<!bao )nhieu|\bhat\b|noise|grain"),
    ("laplacian_var",      r"sharp|do net|\bnet\b|\bmo\b|blur|laplacian|edge|bien"),
    ("mean_luma",          r"do sang|brightness|bright|luma|\btoi\b|\bsang\b|dark"),
]
# Số đo module CV chưa có -> báo thẳng, không trả bừa số khác
UNSUPPORTED = (r"do phan giai|resolution|chieu rong|chieu cao|width|height|kich thuoc|image size|megapixel|"
               r"\bmp\b|\bmb\b|dung luong|aspect|ty le khung|rgb|hue|palette|bang mau|dominant|"
               r"mau chu dao|histogram|nhiet do mau|color temp|colour temp|trung binh .*kenh")

TPL = {
 "vi": {
  "mean_luma":     "Độ sáng trung bình của ảnh: {v}.",
  "rms_contrast":  "Độ tương phản: {v}.",
  "mean_sat":      "Độ bão hòa màu: {v}.",
  "noise_sigma":   "Mức nhiễu/hạt ước lượng: {v}.",
  "laplacian_var": "Lượng biên/chi tiết trong ảnh: {v} (đây không phải phép đo độ nét hay độ mờ).",
  "highlight_clip_pct": "Vùng sáng bị cháy hết (clip): {v}.",
  "shadow_clip_pct":    "Vùng tối bị đen hẳn (clip): {v}.",
  "gray":   "Đây là ảnh đen trắng nên không có độ bão hòa màu.",
  "note":   "Lưu ý: các mức chữ là so với tập ảnh PCCD (ảnh cuộc thi), chỉ mô tả, không phải đánh giá tốt/xấu.",
  "unsup":  "Mình chưa đo được thông số này. Hiện có: độ sáng, tương phản, bão hòa, nhiễu, lượng biên, vùng cháy sáng/mất tối.",
  "clip":   ("gần như không có", "ít", "đáng kể"),
 },
 "en": {
  "mean_luma":     "Mean brightness: {v}.",
  "rms_contrast":  "Contrast: {v}.",
  "mean_sat":      "Color saturation: {v}.",
  "noise_sigma":   "Estimated noise/grain: {v}.",
  "laplacian_var": "Amount of edges/detail: {v} (this is not a direct sharpness or blur measure).",
  "highlight_clip_pct": "Clipped highlights: {v}.",
  "shadow_clip_pct":    "Clipped shadows: {v}.",
  "gray":   "This is a black-and-white image, so it has no color saturation.",
  "note":   "Note: the labels are relative to the PCCD set (competition photos) and are descriptive, not a good/bad judgment.",
  "unsup":  "I can't measure that yet. Available: brightness, contrast, saturation, noise, edge amount, clipped highlights/shadows.",
  "clip":   ("almost none", "little", "notable"),
 },
}

def _clip_label(pct, lang):
    a, b, c = TPL[lang]["clip"]
    return a if pct < 1 else b if pct <= 5 else c

def answer_measure(q_norm, d, lang="en"):
    """Tách câu hỏi theo mệnh đề (. ? ! ;): mệnh đề đo được -> trả lời,
    mệnh đề có thông số chưa hỗ trợ -> gộp thành một dòng báo chưa đo được."""
    import re
    t = TPL[lang]
    keys, unsup = [], False
    for clause in re.split(r"[?.!;]+", q_norm):
        clause = clause.strip()
        if not clause:
            continue
        if re.search(UNSUPPORTED, clause):
            unsup = True
            continue
        for k, p in KEYWORDS:
            if re.search(p, clause) and k not in keys:
                keys.append(k)
    if "highlight_clip_pct" in keys or "shadow_clip_pct" in keys:
        keys = [k for k in keys if k != "mean_luma"]   # "chay sang"/"vung toi" không phải hỏi độ sáng
    if not keys and not unsup:      # hỏi chung chung -> tóm tắt tất cả
        keys = [k for k, _ in KEYWORDS]
    out = []
    for k in keys:
        if k == "mean_sat" and d.get("is_gray"):
            out.append(t["gray"]); continue
        v = d[k]
        if k.endswith("_clip_pct"):
            v = f"{_clip_label(v, lang)} ({v:.1f}%)"
        out.append(t[k].format(v=v))
    if unsup:
        out.append(t["unsup"])
    if keys:
        out.append(t["note"])
    return "\n".join(out)
