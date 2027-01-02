import sys
import re
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

from router.router import route, norm
from cv_module.cv_metrics import measure, describe, load_thresholds
from cv_module.measure_text import answer_measure


VI_WORDS = {"anh","bao","nhieu","khong","cua","nay","gi","nen","va","mau","phan","tram",
            "sang","toi","tuong","hoa","nhan","xet","danh","gia","cuc","minh","giup",
            "chu","co","bi","cho","hay","nhu","nao","dang","duoc","chay","nhiem"}

def detect_lang(text):
    t = text or ""
    if any(ord(c) > 127 for c in t):         
        return "vi"
    hits = sum(w in VI_WORDS for w in re.findall(r"[a-z]+", norm(t)))
    return "vi" if hits >= 1 else "en"        

def handle_measure(image_path, question, lang):
    m = measure(image_path)
    d = describe(m, load_thresholds(), lang)
    return answer_measure(norm(question), d, lang)


def handle_subject(image_path, question, lang):
    from subject_module.subject_map import plan
    from subject_module import florence
    vi = lang == "vi"
    pl = plan(question)
    try:
        r = florence.analyze(image_path, tasks=pl["tasks"], device=DEVICE, cache_dir="cache/florence")
    except florence.FlorenceUnavailable as e:
        return ("Chưa chạy được mô hình mô tả ảnh trên máy này. " if vi else "Image model unavailable here. ") + f"({e})"
    parts = []
    if "caption" in pl["tasks"]: parts.append(("Mô tả (tiếng Anh): " if vi else "Description: ") + r["caption"])
    if "det" in pl["tasks"]:
        w = r["size"][0]; pos = {}
        for b, lab in zip(r["det"]["bboxes"], r["det"]["labels"]):
            cx = (b[0] + b[2]) / 2 / w
            side = ("trái" if vi else "left") if cx < 1/3 else (("phải" if vi else "right") if cx > 2/3 else ("giữa" if vi else "middle"))
            pos.setdefault(lab, []).append(side)
        items = [f"{len(v)} {k} ({', '.join(v)})" for k, v in pos.items()]
        parts.append(("Vật thể phát hiện: " if vi else "Detected objects: ") + ("; ".join(items) or ("không có" if vi else "none")))
    if "ocr" in pl["tasks"]: parts.append(("Chữ đọc được: " if vi else "Text found: ") + (r["ocr"].strip() or ("không thấy chữ" if vi else "none")))
    if pl["limited"]: parts.append("Lưu ý: đây là mô tả tự động, có thể chưa trả lời đúng ý câu hỏi." if vi else "Note: automatic description, may not directly answer the question.")
    return "\n".join(parts)


def handle_critique(image_path, question, lang):
    from pathlib import Path

    vi = lang == "vi"
    try:
        from evidence import build_evidence
        from rag.retriever import retrieve
        from critique.generate import critique
        from critique.qwen import generate_fn
        from critique.present import format_critique

        evidence = build_evidence(str(image_path), device=DEVICE)
        passages_by_aspect, retrieved_ids = retrieve(evidence, top_k=2)
        output, _ = critique(
            str(image_path), Path(image_path).stem, evidence,
            passages_by_aspect, retrieved_ids, generate_fn,
        )
        text = format_critique(output, lang)
        if evidence.get("objects") is None and evidence.get("ocr") is None:
            note = ("Lưu ý: nhận diện vật thể không chạy được." if vi
                    else "Note: object detection did not run.")
            text = f"{text}\n{note}"
        return text
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        prefix = "Không thể tạo nhận xét ảnh" if vi else "Could not generate photo critique"
        return f"{prefix}: {exc}"


def handle_oos(image_path, question, lang):
    if lang == "vi":
        return ("Mình chưa hỗ trợ yêu cầu này. Bạn có thể hỏi về số đo của ảnh "
                "(độ sáng, tương phản...), nội dung/chủ thể, hoặc nhờ nhận xét và gợi ý chỉnh sửa.")
    return ("I can't help with that. You can ask about image measurements "
            "(brightness, contrast...), what is in the photo, or ask for a critique and edit suggestions.")


HANDLERS = {
    "measure": handle_measure,
    "subject": handle_subject,
    "critique": handle_critique,
    "out_of_scope": handle_oos,
}


def answer(image_path, question=None):
    """Route a question, or use the critique handler when no question is given."""
    if not question or not question.strip():
        info = dict(label="critique", layer="no_question", confidence=1.0, reason="No question provided")
    else:
        info = route(question)
    lang = detect_lang(question)
    text = HANDLERS[info["label"]](image_path, question, lang)
    return dict(route=info, answer=text)


if __name__ == "__main__":
    img = sys.argv[1]
    q = sys.argv[2] if len(sys.argv) > 2 else None
    out = answer(img, q)
    print("ROUTE :", out["route"])
    print("ANSWER:", out["answer"])
