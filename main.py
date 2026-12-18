import sys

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
    return "[TODO] Nhánh hỏi chủ thể (Florence-2) chưa làm."


def handle_critique(image_path, question, lang):
    return "[TODO] Đường chính: cache -> triage -> Qwen3-VL + RAG chưa làm."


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
