# ADR-005: Multimodal LLM over local OCR stack

**Status:** Accepted  
**Date:** 2026-05-13

## Context

PDF invoices arrive in three forms: text-layer PDFs (searchable), image-only PDFs (scans), and hybrid PDFs (mixed). We needed to turn them into a representation the extraction LLM can reason about.

The two main approaches considered:

1. **Local OCR stack** — `unstructured[pdf]` + Tesseract/PaddleOCR → text → LLM text call.
2. **Multimodal LLM** — `pymupdf` renders pages to PNG → base64 images → LLM vision call.

## Decision

Use **multimodal LLM with `pymupdf`**. No local OCR, no `unstructured`.

## Rationale

**Dependency footprint.** `unstructured[pdf]` pulls in PyTorch (~2 GB), Detectron2 or LayoutLMv3 for layout detection, and native Tesseract/PaddleOCR binaries. This makes the Docker image 3–4 GB and adds GPU-optional complexity. `pymupdf` is a ~30 MB C extension with no ML dependencies.

**Task shift: CPU-bound → IO-bound.** Local OCR is CPU-bound (or GPU-bound). Multimodal LLM calls are IO-bound network requests. arq + asyncio is purpose-built for IO concurrency; with local OCR we'd need process-level parallelism (multiprocessing) instead.

**Universal coverage.** A multimodal LLM handles text-layer PDFs, scans, and mixed layouts identically — it reads the visual representation, not the embedded text stream. A local OCR pipeline needs different code paths for each document type (text extraction vs OCR branch), with quality varying by scanner resolution and language.

**Layout understanding.** Receipts often use two-column layouts, aligned totals, or rotated text that confuse naive OCR → text → LLM pipelines. The vision model sees the layout directly and reasons about spatial relationships.

**Trade-off acknowledged.** Multimodal calls are more expensive per document than a text call on OCR-extracted text. For documents where the PDF has a clean text layer, we pay for vision unnecessarily. This is the accepted cost of keeping the stack simple and the Docker image small.

## Consequences

- `src/extraction/loaders.py` uses `pymupdf` to render each page to PNG and base64-encode it.
- Prompts in `src/extraction/prompts.py` pass images as `image_url` content blocks (`data:image/png;base64,...`).
- The `Dockerfile` installs only `pymupdf` — no Tesseract, no PyTorch, no CUDA.
- OCR is listed as an optional extra in `pyproject.toml` (`pip install -e ".[ocr]"`) for future experimentation, but is not used in the main pipeline.
