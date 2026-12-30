"""Florence-2: nạp lười, chạy theo task, cache JSON theo ảnh."""
import hashlib
import json
from pathlib import Path

TASK_TOKEN = {"caption": "<MORE_DETAILED_CAPTION>", "det": "<OD>", "ocr": "<OCR>"}  # CẦN KIỂM TRA tên task
_cache = {}

class FlorenceUnavailable(RuntimeError): pass

def load_model(device="cpu", size="base"):
    key = (device, size)
    if key in _cache: return _cache[key]
    try:
        import torch
        from transformers import Florence2ForConditionalGeneration, AutoProcessor
        name = f"florence-community/Florence-2-{size}"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        # CẦN KIỂM TRA: trust_remote_code và tương thích phiên bản transformers
        model = Florence2ForConditionalGeneration.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        proc = AutoProcessor.from_pretrained(name)
    except Exception as e:
        raise FlorenceUnavailable(f"Không nạp được Florence-2: {e}") from e
    _cache[key] = (model, proc, dtype)
    return _cache[key]

def run_task(image, task, device="cpu", size="base"):
    model, proc, dtype = load_model(device, size)
    tok = TASK_TOKEN[task]
    inp = proc(text=tok, images=image, return_tensors="pt").to(device, dtype)  # CẦN KIỂM TRA
    out = model.generate(input_ids=inp["input_ids"], pixel_values=inp["pixel_values"], max_new_tokens=512, num_beams=3, do_sample=False)
    text = proc.batch_decode(out, skip_special_tokens=False)[0]
    return proc.post_process_generation(text, task=tok, image_size=image.size)[tok]

def analyze(image_path, tasks=("caption", "det", "ocr"), device="cpu", size="base", cache_dir=None):
    try:
        from PIL import Image
    except Exception as e:
        raise FlorenceUnavailable(f"Không nạp được Florence-2: {e}") from e
    p = Path(image_path)
    image_hash = hashlib.sha256(p.read_bytes()).hexdigest()
    model_name = f"Florence-2-{size}"
    cf = Path(cache_dir) / f"{p.stem}_{model_name}_{image_hash}.json" if cache_dir else None
    res = json.loads(cf.read_text(encoding="utf-8")) if cf and cf.exists() else {}
    img = None
    for t in tasks:
        if t in res: continue
        from PIL import ImageOps
        img = img or ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        res["size"] = list(img.size)
        res[t] = run_task(img, t, device, size)
        if cf:
            cf.parent.mkdir(parents=True, exist_ok=True)
            cf.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res

def run_folder(image_dir, out_dir, limit=5, device="cuda", size="base"):
    """Chạy nhiều ảnh, bỏ qua ảnh đã có cache."""
    # CHÚ Ý: ảnh PCCD có thể không có đuôi file; nếu thế, sửa bộ lọc đuôi cho phù hợp
    files = sorted(p for p in Path(image_dir).iterdir() if p.is_file() and not p.name.startswith("."))[:limit]
    for f in files: analyze(f, device=device, size=size, cache_dir=out_dir)
    return len(files)
