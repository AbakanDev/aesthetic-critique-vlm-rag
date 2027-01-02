"""Lazy Qwen3-VL generation adapter."""
from __future__ import annotations

_MODEL = None
_PROCESSOR = None


def generate_fn(prompt, image_path) -> str:
    """Generate with Qwen3-VL-4B-Instruct, loading its model on first use."""
    global _MODEL, _PROCESSOR
    if _MODEL is None or _PROCESSOR is None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        _MODEL = Qwen3VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen3-VL-4B-Instruct", torch_dtype=torch.float16, device_map="auto"
        )
        _PROCESSOR = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
        _PROCESSOR.image_processor.size = {"longest_edge": 1280 * 32 * 32, "shortest_edge": 256 * 32 * 32}
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt},
    ]}]
    inputs = _PROCESSOR.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    inputs = inputs.to(_MODEL.device)
    input_length = inputs["input_ids"].shape[-1]
    generated = _MODEL.generate(**inputs, do_sample=False, max_new_tokens=2048)
    return _PROCESSOR.decode(generated[0][input_length:], skip_special_tokens=True)
