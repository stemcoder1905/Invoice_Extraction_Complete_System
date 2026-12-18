# Project Audit Report — Invoice-Extraction-Model

**Audit Date:** 2026-12-18  
**Project Root:** `C:\Users\DELL\Invoice-Extraction-Model`  
**Target Environment:** Windows 10, Python 3.12.10, Intel Core i5-1245U (CPU-only, no NVIDIA GPU)

---

## Executive Summary

1. **No neural model weights exist in the repository:** `.gitignore` ignores `*.onnx`, `*.bin`, `*.pt`, `*.pth`, `*.safetensors`, and `*.pkl`. All neural model directories (`layoutlmv3_onnx_int8/`, `layoutlmv3_onnx_fp32/`, `layoutlmv3_customs_onnx_fp32/`, `layoutlmv3_customs_cpu_ckpt/`, `layoutlmv3_base_local/`, `models/invoice_ner_portable/`, `models/lilt_best_pt/`, `models/lilt_invoice_finetuned/`, `models/lilt_onnx_int8/`) contain only config/tokenizer files and **zero weight files**. Only `lgbm_splitter.txt` and `models/lgbm_booster.txt` contain trained weights.
2. **Active pipeline (`main_pipeline.py`) is purely heuristic/regex:** `HeadlessInvoicePipeline` never invokes LayoutLMv3, LiLT, or LightGBM entity extraction (`models/lgbm_booster.txt`).
3. **Training datasets are unverified, severely imbalanced, and leaked:**
   - `outputs/*_result.json` contains 740 `"VALID"` records, yet **430 lack `invoice_number`**, **148 lack `invoice_value`**, **87 lack `currency`**, and **51 lack `invoice_date`**.
   - `training_data/label_audit.csv` marks **all 769 rows as `REVIEW`** (only 1/769 has all 4 required fields `MATCHED`; 0/769 have all 6 audited fields `MATCHED`/`NOT_PROVIDED`).
   - `train.jsonl` (792 rows) and `val.jsonl` (47 rows) have **7 overlapping PDF paths** and **9 overlapping normalized base stems** (`_signed` vs unsigned copies).
   - 93.6% of tokens in `train.jsonl` (`241,281 / 257,724`) are `O`, and **25 of 57 BIO classes** have zero training examples.
   - `outputs/cpu_training_metrics.json` reports LayoutLMv3 validation F1 = **0.1053** (8 of 9 evaluated entities scored **0.0000 F1**).
4. **Multiple scripts have syntax errors, missing imports, hardcoded paths, or runtime crashes**, and four incompatible JSON output schemas exist across the codebase.

---

## Inventory of Model Directories & Actual Weights

| Directory / File | Expected Format | Actual Weights Present? | Loadable? |
| :--- | :--- | :--- | :--- |
| `lgbm_splitter.txt` | LightGBM Booster | Yes (210,949 B, 7 features, 120 trees) | Yes |
| `models/lgbm_booster.txt` | LightGBM Booster | Yes (7,545,079 B, 354 features, 2,144 trees) | Yes (trained on 32/57 classes) |
| `models/lgbm_token_extractor.pkl` | Joblib pickle | **No (Missing)** | Fails (`run_invoice_json.py`) |
| `layoutlmv3_onnx_int8/` | ONNX INT8 | **No (0 `.onnx` files)** | Fails (`step3_layoutlmv3_extractor.py`) |
| `layoutlmv3_onnx_fp32/` | ONNX FP32 | **No (0 `.onnx` files)** | Fails |
| `layoutlmv3_customs_onnx_fp32/` | ONNX FP32 | **No (0 `.onnx` files)** | Fails |
| `layoutlmv3_customs_cpu_ckpt/` | PyTorch / Safetensors | **No (0 weight files)** | Fails |
| `layoutlmv3_base_local/` | PyTorch / Safetensors | **No (0 weight files)** | Falls back to HF Hub |
| `models/invoice_ner_portable/` | PyTorch / Safetensors | **No (0 weight files)** | Fails (`hybrid_extract.py`, `universal_invoice_extractor.py`, `test_pure_model.py`, `eval_ner.py`) |
| `models/lilt_best_pt/`, `lilt_invoice_finetuned/`, `lilt_onnx/`, `lilt_onnx_int8/` | PyTorch / ONNX | **No (0 weight files)** | Fails |
| `~/.cache/huggingface/hub/` | HF Base Models | Yes: `microsoft/layoutlmv3-base` (`501 MB`), `SCUT-DLVCLab/lilt-roberta-en-base` (`523 MB`) | Yes (base pretrained weights only) |

---

## Detailed File-by-File Audit

### 1. `.gitignore`
1. **File name:** `.gitignore`
2. **Exact problem:** Ignores `*.onnx`, `*.bin`, `*.pt`, `*.pth`, `*.safetensors`, `*.pkl`.
3. **Why it occurs:** Binary exclusion patterns were added globally without Git LFS or model-registry download scripts.
4. **Impact:** Cloned/zipped project has config/tokenizer directories without weights, causing `InferenceSession` and `from_pretrained` crashes at runtime.
5. **Recommended fix:** Add explicit weight-presence validation, a model management/export registry under `models/`, and document weight generation/storage (Git LFS or local build scripts).

### 2. `main_pipeline.py`
1. **File name:** `main_pipeline.py`
2. **Exact problem:**
   - Purely heuristic/regex pipeline; no LayoutLMv3/LiLT/LightGBM entity model is invoked.
   - `_extract_parties` (lines 658–683): `STOP_PARTY` skips any row containing `"buyer"`, `"consignee"`, `"shipper"`, `"seller"`, `"exporter"`, `"dhl"`, `"fedex"`, `"ups"`; merges side-by-side columns on the same `y0` row; copies `consignor_name` into `consignee_name` when only one company is detected; extracts no addresses.
   - `_extract_line_items` (lines 481–482): `\b\d{6,10}\b` misclassifies PO numbers, dates (`20261120`), and part numbers as `hs_code`; `re.I` on `(DE|US|...|IN|...)` matches English words like `"in"` and `"us"` as `country_of_origin`; line 338 drops line items containing `"invoice"` or `"total"`; returns `[]` if table headers wrap across two rows.
   - `_global_fallbacks` (lines 710–776): unconditionally overwrites `gross_weight`, `net_weight`, `currency`, and `incoterms`; currency uses fixed `GBP > EUR > USD > INR > CNY` priority and maps bare `$` to `USD`; `invoice_value` falls back to `max(amounts)` across the entire page; hardcodes `country_of_origin == "INDIA"` override.
   - Multi-page consolidation (lines 848–880) merges any page missing `invoice_number` into the previous invoice (pulling Packing Lists/annexures into invoices).
3. **Why it occurs:** Ad-hoc regex and coordinate heuristics grew without a centralized alias system, column-aware party parser, or trained model integration.
4. **Impact:** Missing/wrong invoice numbers, duplicate party names, bogus HS codes and countries, wrong currency/totals, and corrupted multi-page grouping.
5. **Recommended fix:** Refactor into the unified hybrid pipeline using `field_aliases.py`, LayoutLMv3/LightGBM predictions, independent left/right column party clustering, column-aligned HS/CoO extraction, prioritized total/currency detection, and boundary-aware multi-page segmentation.

### 3. `predict_invoice_json.py`
1. **File name:** `predict_invoice_json.py`
2. **Exact problem:**
   - Lines 7–19 inject fake `sklearn`/`scipy` modules into `sys.meta_path` process-wide.
   - Lines 308–317 sort `line_tokens` and declare `raw_rows = []`, then **never assemble `output["line_items"]` from `line_tokens`**, always falling through to the `dec_nums >= 2` regex heuristic (`line 317`).
   - Line 339 contains corrupted currency symbols (`[$???]`).
   - Line 28 defines unused `MODEL_PATH = Path("models/lgbm_token_extractor.pkl")` while line 174 loads `models/lgbm_booster.txt`.
   - Uses a different output schema (`purchase_order_number`, `number_of_packages`, `item_description`, `item_value`) from `main_pipeline.py` and `validator.py`.
3. **Why it occurs:** Iterative patch scripts (`apply_general_rules.py`, `fix_four_bugs.py`, `upgrade_extractor.py`) rewrote the file via string replacement, introducing encoding corruption and dead code.
4. **Impact:** ML line-item predictions are completely discarded, `sklearn`/`scipy` break if imported later in the same process, party names repeat (`validation_report.json` shows 8/43 entries > 80 chars, e.g. `"DIONEX CHINA LIMITED"` repeated 18×), and PO numbers leak into `hs_code`.
5. **Recommended fix:** Remove the `sys.meta_path` hack, assemble `line_items` from predicted tokens + spatial table clustering, unify on the canonical Pydantic schema, and remove patch-script remnants.

### 4. `step1_ocr_reader.py`
1. **File name:** `step1_ocr_reader.py`
2. **Exact problem:**
   - Line 11 instantiates `RapidOCR()` at module import time.
   - Line 353 renders a 100-DPI PNG (`page.get_pixmap(dpi=100)`) on every page even on cache hits and even when callers ignore `image`.
   - Lines 412–413 rotate `ocr_image` for `page.rotation`, but line 353 never rotates `preview_pix`.
   - Lines 63–67 collapse 2-point boxes to `[x0, y0, x0, y0]`.
   - `_deduplicate_tokens` (lines 169–182) only deduplicates exact lowercase string matches, leaving near-duplicate OCR/native tokens on mixed pages.
3. **Why it occurs:** RapidOCR initialization was placed at global scope and preview rendering was coupled unconditionally to token extraction.
4. **Impact:** Slow imports, wasted CPU/RAM during batch runs, and image/bbox misalignment on rotated PDFs.
5. **Recommended fix:** Lazy-load RapidOCR on first OCR call, add `render_images: bool = False`, rotate preview images consistently, fix 2-point box normalization, and improve overlap-based deduplication.

### 5. `smart_reader.py`
1. **File name:** `smart_reader.py`
2. **Exact problem:** Lines 74–77 and 94–95 call `float(box)` directly on RapidOCR polygon coordinates (`[[x1, y1], ...]`), raising `TypeError`. Also requires `pdfplumber` which is missing from `requirements.txt` and environment.
3. **Why it occurs:** Polygon lists were treated as scalar floats instead of taking `min`/`max` over `x` and `y` vertices.
4. **Impact:** Immediate crash whenever OCR runs via `smart_reader.py`.
5. **Recommended fix:** Convert polygon points via `min/max` vertex extraction and reuse shared box normalization utilities.

### 6. `step2_lgbm_splitter.py`
1. **File name:** `step2_lgbm_splitter.py`
2. **Exact problem:** Loads `lgbm_splitter.txt` from relative CWD on every `split_invoices_on_page` call without caching the booster; silently falls back to regex if loading fails; `extract_line_features` computes `column_gap_count` which is unused by the 7-feature booster; splitting relies purely on vertical gap + regex header keywords rather than invoice-number/party/page-continuation signals.
3. **Why it occurs:** Model loading wasn't cached and page-level invoice boundaries were oversimplified.
4. **Impact:** Repeated disk reads per page and mis-splitting/over-merging of multi-page invoices and packing lists.
5. **Recommended fix:** Cache the booster cleanly, resolve model path relative to project root, and combine ML boundary signals with invoice-number, vendor/buyer, and continuation cues.

### 7. `step3_layoutlmv3_extractor.py` & `step3_universal_extractor.py`
1. **File name:** `step3_layoutlmv3_extractor.py`, `step3_universal_extractor.py`
2. **Exact problem:**
   - `layoutlmv3_onnx_int8/` has no `.onnx` file, causing `ort.InferenceSession` to fail.
   - `extract_entities` truncates pages at `max_length=512` without sliding windows (`stride=128`), dropping tokens on dense multi-item pages.
   - Aggregates all tokens of a predicted field across the entire page into one string (`entities.setdefault(schema_field, []).append(...)`), merging multiple values (e.g., line items or repeated headers) together.
   - `step3_universal_extractor.py` line 86 sorts `below_vals` with `key=lambda item: (item, item)` (identical tuple comparison) and concatenates `right_vals[:4]` blindly.
3. **Why it occurs:** No sliding-window inference, no span-grouping by `B-`/`I-` and bounding-box proximity, and missing ONNX weights.
4. **Impact:** Crashes without weights; loses entities past token 512; merges separate entities into one string.
5. **Recommended fix:** Support both PyTorch and ONNX Runtime backends with weight checks, sliding windows (`max_length=512`, `stride=128`), BIO span decoding, and spatial entity grouping.

### 8. `hybrid_extract.py`, `universal_invoice_extractor.py`, `custom_extract.py`, `party_extractor.py`
1. **File name:** `hybrid_extract.py`, `universal_invoice_extractor.py`, `custom_extract.py`, `party_extractor.py`
2. **Exact problem:**
   - `hybrid_extract.py` lines 156–211 contain dead duplicate code after `return None` at line 155; dedup key `(idx_sig, ...)` at line 346 never deduplicates; crashes because `models/invoice_ner_portable` lacks weights.
   - `universal_invoice_extractor.py` has duplicate `m_erp10` blocks (lines 199–261), 3× duplicate `m_doc` blocks (lines 391–402), `if False:` dead branch (line 421), overwrites `consignor_name = consignee_name = clean_org` on GSTIN invoices (lines 458–459), hardcodes `"india"`/`"410501"`/`"usa"` override (lines 468–470), and uses `idx_s` in dedup keys (line 481).
   - `party_extractor.py` line 4 repeats `B\.?V\.?|N\.?V\.?|S\.?R\.?L\.?|Pty\.?\s*Ltd\.?` 3 times in `ORG_SUFFIX_RE`, returns keys `"consignor"` / `"consignor address"` / `"consignee"` / `"consignee address"` (incompatible with canonical schema and `build_training_dataset.py`), and copies `consignor` into `consignee` when `"Billed to"` appears (line 132).
   - `custom_extract.py` outputs a custom space-delimited schema (`"invoice no"`, `"consigner name and address"`, `"UOM units"`).
3. **Why it occurs:** Repeated manual edits and copy-paste prototyping across multiple parallel scripts.
4. **Impact:** Duplicate maintenance, schema incompatibility, runtime crashes, and wrong consignor/consignee assignments.
5. **Recommended fix:** Consolidate into one canonical pipeline (`src/`) with clean party extraction and export adapters if legacy flat JSON format is ever needed.

### 9. `_regex_fallback.py` & Patch Scripts (`apply_general_rules.py`, `fix_four_bugs.py`, `fix_patterns.py`, `upgrade_extractor.py`)
1. **File name:** `_regex_fallback.py`
2. **Exact problem:**
   - Encoding corruption turned CJK/currency characters into `?` (line 209 `replace("\uffe5", "?")`, line 300 `(\d{4})\s*?\s*(\d{1,2})\s*?\s*(\d{1,2})`, line 311 `elif "?" in text: result["currency"] = "EUR"` — any `?` sets EUR!, line 328 `[?$?]`).
   - Not integrated into `main_pipeline.py`.
3. **Why it occurs:** Non-UTF8 save corrupted multibyte characters, and patch scripts mutated code via brittle string replacements.
4. **Impact:** Spurious `EUR` currency predictions and fragile regex matching.
5. **Recommended fix:** Preserve valid multilingual/vendor rules cleanly inside `src/extraction/field_aliases.py` and `src/extraction/regex_extractor.py` with proper UTF-8 encoding; archive/remove one-off patch scripts.

### 10. `build_training_dataset.py`, `generate_label_audit.py`, `train_*.py`, `evaluate_model.py`, `eval_ner.py`
1. **File name:** `build_training_dataset.py`, `train_layoutlmv3_cpu.py`, `train_layoutlmv3_dgx.py`, `train_layoutlm_cpu.py`, `train_cpu_to_gpu.py`, `train_lilt.py`, `train_lgbm_extractor.py`, `train_lgbm_splitter.py`, `auto_prelabel.py`, `evaluate_model.py`, `eval_ner.py`
2. **Exact problem:**
   - `build_training_dataset.py` uses unverified `outputs/*_result.json` (`status == "VALID"`) as ground truth despite 430 missing `invoice_number`s; splits by invoice instead of PDF/document (causing 7 PDF overlaps and 9 stem overlaps between train/val); mismatches `party_extractor` keys (`"consignor"` vs `"consignor_name"`); truncates at 512 tokens.
   - `train_layoutlmv3_cpu.py` / `dgx.py` only load `pages[0]` image for multi-page records.
   - `train_layoutlm_cpu.py` hardcodes `layoutlmv3_base_local\vocab.json` as the dataset path.
   - `train_lgbm_splitter.py`, `train_lilt.py`, `auto_prelabel.py`, `test_batch_ocr.py` hardcode `C:\Users\Administrator\Desktop\invoice_ml\...`.
   - `train_lilt.py` augments before splitting train/test.
   - `train_cpu_to_gpu.py` line 24 has `and ... or ...` precedence bug.
   - `evaluate_model.py` compares `predict_invoice_json.py` against unverified `outputs/*_result.json` using substring matching (`norm(gt) in norm(pred)`), inflating accuracy.
3. **Why it occurs:** No verified ground-truth registry existed, no document-level `GroupShuffleSplit` was used, and paths were hardcoded during cross-machine experiments.
4. **Impact:** Models trained on noisy/corrupted labels with train/val leakage; LayoutLMv3 achieved only 0.1053 validation F1; scripts fail on other machines.
5. **Recommended fix:** Enforce verified-only training data, SHA-256 + base-stem deduplication, document-level `GroupShuffleSplit`, 512/128 sliding windows with per-page images, and ground-truth evaluation metrics.

### 11. Broken Legacy / Utility Scripts & Dependencies
1. **File name:** `run_invoice_json.py`, `5_predict_json.py`, `test_pure_model.py`, `batch_benchmark.py`, `upload_app.py`, `requirements.txt`
2. **Exact problem:**
   - `run_invoice_json.py`: `SyntaxError` (line 151), broken regexes (`r'+(?:\.+)?'`), typos (`ensure_asciii`, `"pokens"`, `"rext"`), loads missing `models/lgbm_token_extractor.pkl`.
   - `5_predict_json.py`: Imports nonexistent `schema_config`, `1_extract_tokens`, `3_train_page_splitter`, plus `TypeError`/`AttributeError` on lines 58, 150, 165, 172.
   - `test_pure_model.py`: `Path(sys.argv)` instead of `Path(sys.argv[1])`.
   - `batch_benchmark.py`: Reads missing keys `validation_errors` and `raw_merged_fields`.
   - `upload_app.py`: Uses deprecated `cgi` (removed in Python 3.13) and raw HTML interpolation (XSS).
   - `requirements.txt`: Missing `rapidocr_onnxruntime`, `pydantic`, `joblib`, `optimum`, `pdfplumber`, `openpyxl`, `rapidfuzz`, `fastapi`, `pytest`; includes conflicting `onnxruntime` + `onnxruntime-gpu`.
3. **Why it occurs:** Abandoned prototype versions and incomplete dependency tracking.
4. **Impact:** Scripts crash immediately; `pip install -r requirements.txt` fails to install required runtime dependencies.
5. **Recommended fix:** Consolidate into `src/` + FastAPI endpoint, remove/retire broken legacy scripts after verification, and update `requirements.txt`.

### 12. Schema & Validation (`validator.py`)
1. **File name:** `validator.py`
2. **Exact problem:** Existing `outputs/*_result.json` were generated before the latest `validator.py` edits (old outputs lack `"validation"` block and marked missing-required-field invoices as `"VALID"`). Current schema lacks `due_date`, `reference_number`, `subtotal`, `tax_amount`, `discount`, `freight_charges`, `buyer_name`, `seller_name`, `tracking_id`, `cbm`, `eccn`, and line-item `product_code`, `part_number`, `unit`, `tax`, `currency`, confidence/source metadata.
3. **Why it occurs:** Schema evolved independently across `validator.py`, `build_training_dataset.py`, `predict_invoice_json.py`, and `universal_invoice_extractor.py`.
4. **Impact:** Downstream consumers cannot rely on consistent JSON structure or confidence/reconciliation metadata.
5. **Recommended fix:** Define one canonical Pydantic v2 schema in `src/validation/schema.py` covering all required invoice and line-item fields, normalization, reconciliation (subtotal + tax + freight - discount), and confidence/source tracking, and keep `validator.py` as a clean backward-compatible wrapper.
