# Invoice-Extraction-Model

CPU-compatible hybrid Invoice Extraction System combining Document AI (**LayoutLMv3**), Traditional ML (**LightGBM** / **XGBoost** / **Random Forest** / **Logistic Regression** / **CRF**), **RapidOCR** + **PyMuPDF**, centralized **RapidFuzz + Regex Field Aliases**, **2D Spatial Table & Party Extraction**, and **Pydantic v2** validation.

---

## Project Structure

```text
Invoice-Extraction-Model/
├── src/
│   ├── ocr/reader.py               # Lazy RapidOCR, SHA-256 cache, rotated-page & polygon bbox fixes
│   ├── extraction/
│   │   ├── field_aliases.py        # Canonical aliases, abbreviations, RapidFuzz & context guards
│   │   ├── normalizer.py           # Currency, HS code, country, date & repeat normalization
│   │   ├── party_extractor.py      # Column-independent consignor/consignee & address extraction
│   │   ├── regex_extractor.py      # UTF-8 multilingual & vendor-specific fallback rules
│   │   └── spatial_extractor.py    # 2D key-value pairing & line-item table / ML assembly
│   ├── ml/
│   │   ├── model_manager.py        # Unified model registry & weight-presence validation
│   │   ├── features.py             # 354-dim token/layout/context features & CRF dicts
│   │   ├── layoutlmv3.py           # Sliding-window (512/128) CPU LayoutLMv3 trainer & ONNX export
│   │   ├── traditional.py          # LightGBM (.txt + meta.json) & multi-model comparison
│   │   └── page_splitter.py        # Multi-page & multi-invoice boundary segmentation
│   ├── validation/schema.py        # Canonical Pydantic v2 invoice & line-item schema
│   ├── pipeline/
│   │   ├── hybrid_pipeline.py      # Canonical hybrid extraction pipeline
│   │   └── api.py                  # FastAPI upload & extraction endpoint
│   └── utils/
│       ├── text_utils.py           # Locale number parsing & bbox normalization
│       └── dataset_audit.py        # SHA-256/stem dedup, leakage audit & verified BIO builder
├── tests/                          # Pytest suite (48 unit & integration tests)
├── reports/                        # Audit, alias-audit & evaluation reports
├── models/                         # Consistent model storage & metadata
├── _backup_original/               # Backup of original pre-repair files
├── AUDIT_REPORT.md                 # Full codebase & dataset audit
└── requirements.txt
```

---

## Windows PowerShell Commands

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Run Automated Tests (`pytest`)
```powershell
python -m pytest tests/ -v
```

### 3. Run Canonical Extraction Pipeline (Single PDF or Batch)
```powershell
python main_pipeline.py "raw_invoices\2060982770_INV_20261126_7715.pdf"
python predict_invoice_json.py "raw_invoices\2060982770_INV_20261126_7715.pdf"
python batch_benchmark.py --input-dir raw_invoices --max-files 15
```

### 4. Start FastAPI Upload & Extraction Server
```powershell
python upload_app.py
# Open http://127.0.0.1:8080 or POST multipart file to http://127.0.0.1:8080/extract
```

### 5. Run Dataset Quality & Leakage Audit
```powershell
python build_training_dataset.py --audit-only
```

### 6. Build Verified Dataset & Train Models
Option A — Generate an audited review sheet from `raw_invoices/`, approve verified rows in Excel (`approval_status = APPROVED`), and import:
```powershell
python prepare_review_sheet.py --fast-only   # cached + digital PDFs (add without --fast-only to OCR remaining scanned PDFs)
# Open training_data\review_for_approval.csv, inspect/correct fields, and set approval_status = APPROVED on verified rows
python build_training_dataset.py --approve-csv training_data\review_for_approval.csv
```

Option B — Build directly from an existing verified JSONL file (`"verified": true`):
```powershell
python build_training_dataset.py --verified-gt training_data\verified_ground_truth.jsonl
```

Then train and evaluate:
```powershell
python train_lgbm_extractor.py
python train_layoutlmv3_cpu.py --epochs 8 --batch-size 2 --grad-accum 4 --export-onnx
```

### 7. Evaluate on Verified Ground Truth
```powershell
python evaluate_model.py --gt training_data\verified_ground_truth.jsonl
```

---

## Ground Truth & Current Model Status

- **Available weights on disk:** `lgbm_splitter.txt` and `models/lgbm_booster.txt` (with `models/lgbm_meta.json`). Base pretrained `microsoft/layoutlmv3-base` and `SCUT-DLVCLab/lilt-roberta-en-base` exist in the local Hugging Face cache.
- **LayoutLMv3 fine-tuned weights:** Not yet present because `training_data/label_audit.csv` currently has `0` approved rows (`769` marked `REVIEW`) and no verified ground-truth file exists yet. Training and ground-truth evaluation scripts enforce verified-only data (`training_data/verified_ground_truth.jsonl`) to prevent training on noisy or leaked outputs.
