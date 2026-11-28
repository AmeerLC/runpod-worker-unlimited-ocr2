# Unlimited-OCR-2 on RunPod Serverless (v1)

Model: [baidu/Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2), MIT license,
3B parameters, BF16, needs `trust_remote_code=True`. This worker uses the model card's
plain Transformers path (`model.infer` / `model.infer_multi`), one request at a time.

Files: `handler.py`, `Dockerfile`, `requirements.txt`, `.dockerignore`, `test_input.json`.

## What's confirmed vs. guessed

Confirmed from the model card: repo id, pinned library versions (torch 2.13.0,
transformers 4.52.1, Python 3.10), BF16 loading, the `infer` / `infer_multi` calls,
and that the authors tested on an A800 80GB.

Guessed (not stated on the card, please watch for these on first run):
- **VRAM.** The card gives no figure. 3B in BF16 is about 7 GB of weights, so a
  24 GB GPU should handle single pages. Long multi-page jobs may need 48 GB.
- **CUDA.** torch 2.13.0 on PyPI is built for CUDA 13, so workers need a host
  driver that supports CUDA 13. In the endpoint's advanced settings, limit
  **CUDA versions** to 13.0 and newer.
- **Return shape.** The card shows `infer` returning text and `infer_multi`
  returning `(text, num_tokens)`. The handler also saves `result.md` and falls back
  to it, so either way you get text.
- **`crop_mode`** (checked in the model code): single pages are tiled by default;
  pass `"crop_mode": false` to use one global view instead.

## Why not RunPod's ready-made SGLang worker?

Unlimited-OCR-2 most likely doesn't run on stock SGLang. Baidu's README says to install a
*customized* SGLang wheel from their repo (`sglang-0.5.20.dev...`), plus a custom
chat template (`unlimited-ocr`), a custom logit processor and `SGLANG_UOCR_*`
settings. RunPod's SGLang worker ships a regular SGLang release, so it most likely
can't load this model. (Not tested; that's my reading of the README.) So v1 stays
on this small Transformers worker.

## 1. Put these files in a GitHub repo

Repo root should contain `Dockerfile`, `handler.py`, `requirements.txt`,
`.dockerignore` (README and test file optional). Public or private both work.

## 2. Create the endpoint in the RunPod console

1. In RunPod **Settings → Connections**, link your GitHub account (one per RunPod account).
2. Go to **Serverless** → **New Endpoint** → **GitHub repo**, pick the repo and the
   `main` branch. Dockerfile path: leave as root.
3. **Model** (model caching): enter `baidu/Unlimited-OCR-2`. RunPod downloads the
   weights once and mounts them at `/runpod-volume/huggingface-cache/hub/`; the
   handler picks them up from there automatically.
4. **GPU:** pick **24 GB** (L4, RTX A5000, RTX 4090) first, and tick **48 GB**
   (A6000 / L40S) as a fallback.
5. **Workers:** Active (min) `0` so idle costs nothing; Max `1` to start. Idle timeout ~60 s.
6. **Container disk:** 20 GB (the image itself is ~8 to 10 GB with PyTorch and CUDA).
7. **Execution timeout:** 600 s to start; long multi-page jobs need more.
8. Env vars (optional): `MAX_PAGES` (default 20).
9. Click **Deploy**. RunPod builds the image (watch the **Builds** tab; the
   `docker build` step must finish within 30 minutes, which this one should).
   Every push to `main` triggers a rebuild.

## 3. Test it in the console

Open the endpoint → **Requests** tab, paste this (with a real image URL), and run:

```json
{"input": {"image_url": "https://example.com/your-page.png"}}
```

Expected output:

```json
{"text": "...parsed document...", "pages": 1}
```

Other accepted inputs:

```json
{"input": {"image_base64": "<base64 or data:image/png;base64,...>"}}
{"input": {"images": ["https://.../p1.png", "https://.../p2.png"]}}
```

Calling it from code (Python, curl, with your API key) is the next step, in its own thread.

## Later improvements

- The model card recommends a custom SGLang build for high throughput and very long
  documents. Worth it once v1 works and you need concurrency.
- PDF input (render pages with PyMuPDF at 300 dpi, as the card does).
