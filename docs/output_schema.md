# Critique output schema

The critique flow is:

**image + evidence + RAG passages -> Qwen chooses status -> code checks -> output**

Evidence comes from [`evidence.py`](../evidence.py): CV measurements and labels
are under `cv`; Florence detections and OCR are under `objects` and `ocr`.
The model uses the instruction in [`prompts/critique_status.txt`](../prompts/critique_status.txt)
and the shape in [`templates/critique_output_template.json`](../templates/critique_output_template.json).
`handle_critique` remains a TODO; this document defines the intended contract.

## Top-level object

The output has exactly `image_id`, `aspects`, `overall_score`, and
`priority_fixes`. Code adds `image_id` and computes `priority_fixes` before
calling `validate()`. `aspects` has exactly these keys, in
order: `subject_of_photo`, `use_of_camera`, `depth_of_field`, `focus`,
`color_lighting`, `composition`, `general_impression`.
`overall_score` is a number from 1 through 10 or null. `priority_fixes` is
computed by code as aspect names for weaknesses other than `general_impression`,
sorted by lowest score first (ties follow aspect order).

## Aspect object

Every aspect has exactly `status`, `assessment`, `score`, `observation`,
`sources`, and `suggestion`. `status` is `ok` or `insufficient`.

For `ok`, assessment is `strength`, `weakness`, or `neutral`; score is an
integer from 1 through 10; observation is a non-empty string; and sources is a
non-empty list drawn from `image`, `cv`, `det`, and `rag`. CV attribution
requires CV evidence. `det` attribution requires Florence objects or OCR. `rag`
attribution requires a retrieved passage.

For `insufficient`, assessment, score, and suggestion are null. Sources must
still be a list (which may be empty), use only `image`, `cv`, `det`, and `rag`,
and satisfy the same evidence requirements. Observation states what cannot be
judged. Insufficient status is used when nothing concrete
can be pointed to in the image or evidence. In particular, the current evidence
does not measure sharpness or blur, so focus claims must be visually grounded.

A weakness has a suggestion when a passage was retrieved for that aspect,
except `general_impression`. The template's `suggestion` field can also be
null. A suggestion is either null or an object with
exactly non-empty string `text` and `rag_id`; that ID must belong to the
retrieved passages for the same aspect. Weaknesses without a retrieved passage
have a null suggestion. Strengths, neutral assessments, and all
`general_impression` assessments have a null suggestion.

For `use_of_camera`, describe visible effects only. Do not mention ISO,
aperture, lens, camera model, shutter speed, f/<number>, DSLR, or tripod in the
observation or `suggestion.text`. Output text is in English.

## Validation and generation fallback

[`schema.py`](../schema.py) provides `validate(output, evidence, retrieved_ids)`
to return a list of contract errors. `retrieved_ids` maps each aspect name to
the set of passage IDs retrieved for that aspect. `priority_fixes(output)`
computes the weakness ordering in code. If generation still fails after retries,
`fallback_aspect()` returns a conservative insufficient object; the caller must
log that fallback separately as a generation failure.
