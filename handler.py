"""RunPod serverless worker for baidu/Unlimited-OCR-2.

Input (job["input"]), one of:
  {"image_url": "https://..."}                 single page from a URL
  {"image_base64": "<base64 or data: URI>"}     single page as base64
  {"images": ["https://...", "data:...", ...]}  several pages of one document

Optional:
  {"crop_mode": true}   single page only. true = dynamic tiling ("gundam", the
                        model's default for one page), false = one global view.

Output:
  {"text": "<parsed document text>", "pages": <int>}
  or {"error": "..."} on bad input.
"""

import base64
import io
import os
import shutil
import tempfile
import time

# Use RunPod's cached model (endpoint "Model" field) when it is mounted.
# It follows the Hugging Face cache layout, so pointing HF_HUB_CACHE at it lets
# from_pretrained() find the weights without downloading. This must be set
# before transformers / huggingface_hub are imported.
RUNPOD_HF_CACHE = "/runpod-volume/huggingface-cache/hub"
if os.path.isdir(RUNPOD_HF_CACHE):
    os.environ["HF_HUB_CACHE"] = RUNPOD_HF_CACHE
    print(f"Using RunPod model cache at {RUNPOD_HF_CACHE}", flush=True)
else:
    print("RunPod model cache not found; weights will download on first start.", flush=True)

import requests
import runpod
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = os.environ.get("MODEL_NAME", "baidu/Unlimited-OCR-2")
MAX_PAGES = int(os.environ.get("MAX_PAGES", "20"))
DOWNLOAD_TIMEOUT = int(os.environ.get("DOWNLOAD_TIMEOUT", "30"))

# Load once per worker, outside the handler, so warm requests skip this.
print(f"Loading {MODEL_NAME} ...", flush=True)
_t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = (
    AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    )
    .eval()
    .cuda()
)
print(f"Model loaded in {time.time() - _t0:.1f}s", flush=True)


def _load_image_bytes(src: str) -> bytes:
    """Accept an http(s) URL, a data: URI, or raw base64."""
    if src.startswith(("http://", "https://")):
        r = requests.get(src, timeout=DOWNLOAD_TIMEOUT)
        r.raise_for_status()
        return r.content
    if src.startswith("data:"):
        src = src.split(",", 1)[1]
    return base64.b64decode(src)


def _save_as_png(data: bytes, path: str) -> None:
    """Decode with Pillow (validates the image) and save as RGB PNG."""
    img = Image.open(io.BytesIO(data))
    img.convert("RGB").save(path, format="PNG")


def _extract_text(result, out_dir):
    """Normalise what infer()/infer_multi() return into a string.

    The card shows infer() returning text and infer_multi() returning
    (text, num_tokens). If neither gives a string, fall back to the
    result.md file the model writes when save_results=True.
    """
    if isinstance(result, (tuple, list)) and result:
        result = result[0]
    if isinstance(result, dict):
        result = result.get("text")
    if isinstance(result, str) and result.strip():
        return result
    md = os.path.join(out_dir, "result.md")
    if os.path.isfile(md):
        with open(md, encoding="utf-8") as f:
            return f.read()
    return "" if result is None else str(result)


def handler(job):
    inp = job.get("input") or {}

    sources = []
    if inp.get("images"):
        sources = list(inp["images"])
    elif inp.get("image_url"):
        sources = [inp["image_url"]]
    elif inp.get("image_base64"):
        sources = [inp["image_base64"]]
    else:
        return {"error": "Provide 'image_url', 'image_base64', or 'images'."}

    if len(sources) > MAX_PAGES:
        return {"error": f"Too many pages ({len(sources)}); limit is {MAX_PAGES}."}

    workdir = tempfile.mkdtemp(prefix="uocr_")
    try:
        paths = []
        for i, src in enumerate(sources):
            try:
                data = _load_image_bytes(src)
                path = os.path.join(workdir, f"page_{i + 1:04d}.png")
                _save_as_png(data, path)
                paths.append(path)
            except Exception as e:  # bad URL, bad base64, not an image
                return {"error": f"Could not load image {i + 1}: {e}"}

        out_dir = os.path.join(workdir, "out")
        os.makedirs(out_dir, exist_ok=True)

        with torch.inference_mode():
            if len(paths) == 1:
                kwargs = {}
                if "crop_mode" in inp:
                    # infer() takes crop_mode (default None = tile a single page).
                    kwargs["crop_mode"] = bool(inp["crop_mode"])
                result = model.infer(
                    tokenizer,
                    image_file=paths[0],
                    output_path=out_dir,
                    save_results=True,
                    **kwargs,
                )
            else:
                result = model.infer_multi(
                    tokenizer,
                    image_files=paths,
                    output_path=out_dir,
                    save_results=True,
                )

        return {"text": _extract_text(result, out_dir), "pages": len(paths)}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        torch.cuda.empty_cache()


runpod.serverless.start({"handler": handler})
