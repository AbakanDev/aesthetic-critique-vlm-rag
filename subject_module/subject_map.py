"""Câu hỏi chủ thể -> task Florence-2. Chỉ dùng từ khóa, không gọi model."""
import re
from router.router import norm

OCR_RE = re.compile(r"\btext\b|co chu|chu nao|chu gi|\bocr\b|bien bao|\bread\b")
DET_RE = re.compile(r"bao nhieu|how many|dem giup|dem so|\bcount|liet ke|\blist\b|objects?|vat the|doi tuong|ben (trai|phai)|on the (left|right)|o giua|in the middle|vi tri|where")
LIMIT_RE = re.compile(r"mac gi|dang lam gi|\bdoing\b|mau gi|what colou?r|cam (cai )?gi|holding|kind of|landmark|flower|loai gi|smiling")

def plan(question):
    """Trả dict {tasks: [...], limited: bool}. tasks gồm caption, det, ocr."""
    q = norm(question or "")
    tasks = []
    if OCR_RE.search(q): tasks.append("ocr")
    if DET_RE.search(q): tasks.append("det")
    limited = bool(LIMIT_RE.search(q))
    if not tasks or limited: tasks.insert(0, "caption")
    return dict(tasks=tasks, limited=limited)
