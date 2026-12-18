"""CPU-compatible LayoutLMv3 token classification with sliding windows (512/128) & ONNX export."""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Any, Optional
import numpy as np
import pymupdf
import torch
from PIL import Image

from src.ml.model_manager import (
    LAYOUTLMV3_DIR,
    MissingModelWeightsError,
    PROJECT_ROOT,
    resolve_layoutlmv3_model,
    save_model_metadata,
)
from src.utils.text_utils import strip_cjk

BASE_MODEL_ID = "microsoft/layoutlmv3-base"

LAYOUTLM_LABEL_MAP = {
    "BILLER": "consignor_name",
    "INVOICE_NUMBER": "invoice_number",
    "INVOICE_DATE": "invoice_date",
    "DUE_DATE": "due_date",
    "INVOICE_VALUE": "invoice_value",
    "TOTAL": "invoice_value",
    "SUBTOTAL": "subtotal",
    "TAX_AMOUNT": "tax_amount",
    "DISCOUNT": "discount",
    "CURRENCY": "currency",
    "CONSIGNOR_NAME": "consignor_name",
    "CONSIGNOR_ADDRESS": "consignor_address",
    "CONSIGNEE_NAME": "consignee_name",
    "CONSIGNEE_ADDRESS": "consignee_address",
    "BUYER_NAME": "buyer_name",
    "SELLER_NAME": "seller_name",
    "PO_NUMBER": "po_number",
    "PURCHASE_ORDER_NUMBER": "po_number",
    "REFERENCE_NUMBER": "reference_number",
    "INCOTERMS": "incoterms",
    "HS_CODE": "hs_code",
    "GROSS_WEIGHT": "gross_weight",
    "NET_WEIGHT": "net_weight",
    "PACKAGES_COUNT": "packages_count",
    "NUMBER_OF_PACKAGES": "packages_count",
    "COUNTRY_OF_ORIGIN": "country_of_origin",
    "FREIGHT_CHARGES": "freight_charges",
    "TRACKING_ID": "tracking_id",
    "CONTAINER_NUMBER": "container_number",
    "CBM": "cbm",
    "ECCN": "eccn",
}

LINE_ITEM_ENTITY_TYPES = {
    "ITEM_NO", "ITEM_CODE", "PRODUCT_CODE", "PART_NUMBER", "ITEM_DESCRIPTION",
    "HS_CODE", "QUANTITY", "ITEM_QUANTITY", "UOM", "UNIT", "UNIT_PRICE",
    "ITEM_UNIT_PRICE", "ITEM_DISC", "TAX", "ITEM_VALUE", "AMOUNT", "ITEM_AMOUNT",
}


def resolve_base_layoutlmv3_source() -> str:
    local_dir = PROJECT_ROOT / "layoutlmv3_base_local"
    if any((local_dir / w).is_file() for w in ("model.safetensors", "pytorch_model.bin")):
        return str(local_dir)
    return BASE_MODEL_ID


def encode_page_sliding_windows(
    processor: Any,
    image: Image.Image,
    words: list[str],
    boxes: list[list[int]],
    word_labels: Optional[list[int]] = None,
    max_length: int = 512,
    stride: int = 128,
) -> list[dict[str, Any]]:
    """Encode a page into overlapping 512-token windows with 128-token stride.

    Preserves exact word_ids alignment across every overflowing chunk without truncation loss.
    """
    if not words:
        return []

    clean_boxes = [
        [max(0, min(1000, int(b[0]))), max(0, min(1000, int(b[1]))),
         max(0, min(1000, int(b[2]))), max(0, min(1000, int(b[3])))]
        for b in boxes
    ]

    kwargs: dict[str, Any] = {
        "images": image.convert("RGB"),
        "text": words,
        "boxes": clean_boxes,
        "truncation": True,
        "padding": "max_length",
        "max_length": max_length,
        "stride": stride,
        "return_overflowing_tokens": True,
    }
    if word_labels is not None:
        kwargs["word_labels"] = word_labels

    enc = processor(**kwargs)
    num_chunks = len(enc["input_ids"])
    windows: list[dict[str, Any]] = []
    for chunk_idx in range(num_chunks):
        item = {
            "input_ids": enc["input_ids"][chunk_idx],
            "attention_mask": enc["attention_mask"][chunk_idx],
            "bbox": enc["bbox"][chunk_idx],
            "pixel_values": enc["pixel_values"][chunk_idx],
            "word_ids": enc.word_ids(batch_index=chunk_idx),
        }
        if "labels" in enc:
            item["labels"] = enc["labels"][chunk_idx]
        windows.append(item)
    return windows


class LayoutLMv3InvoiceExtractor:
    """CPU-compatible LayoutLMv3 token classifier supporting PyTorch and ONNX Runtime."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        prefer_onnx: bool = False,
        require_weights: bool = True,
    ):
        if model_dir is not None:
            resolved = Path(model_dir)
            if (resolved / "model_quantized.onnx").is_file() or (resolved / "model.onnx").is_file():
                backend = "onnx"
            elif (resolved / "model.safetensors").is_file() or (resolved / "pytorch_model.bin").is_file():
                backend = "pytorch"
            else:
                resolved = None
                backend = "none"
        else:
            resolved, backend = resolve_layoutlmv3_model(prefer_onnx=prefer_onnx)

        if resolved is None or backend == "none":
            if require_weights:
                raise MissingModelWeightsError(
                    "No LayoutLMv3 model weights found in models/layoutlmv3/ or layoutlmv3_onnx_int8/. "
                    "Train on verified data or export ONNX weights before running LayoutLMv3 inference."
                )
            self.available = False
            self.backend = "none"
            self.model_dir = None
            return

        self.available = True
        self.backend = backend
        self.model_dir = resolved

        from transformers import AutoModelForTokenClassification, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(str(resolved), apply_ocr=False)
        cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in cfg["id2label"].items()}

        if backend == "onnx":
            import onnxruntime as ort
            onnx_file = resolved / "model_quantized.onnx"
            if not onnx_file.is_file():
                onnx_file = resolved / "model.onnx"
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self.session = ort.InferenceSession(
                str(onnx_file), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            self.model = None
        else:
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
            self.model = AutoModelForTokenClassification.from_pretrained(str(resolved))
            self.model.eval()
            self.session = None

    def predict_page_tokens(
        self,
        tokens: list[dict[str, Any]],
        page_image: Image.Image,
        max_length: int = 512,
        stride: int = 128,
    ) -> list[dict[str, Any]]:
        """Predict BIO tag and probability for every token on a page using sliding windows."""
        if not self.available or not tokens:
            return []

        valid_tokens: list[dict[str, Any]] = []
        words: list[str] = []
        boxes: list[list[int]] = []
        for t in tokens:
            txt = strip_cjk(str(t.get("text", "")))
            box = t.get("bbox") or t.get("box")
            if not txt or not box or len(box) != 4:
                continue
            valid_tokens.append(t)
            words.append(txt)
            boxes.append([int(v) for v in box])

        if not words:
            return []

        windows = encode_page_sliding_windows(
            self.processor, page_image, words, boxes, max_length=max_length, stride=stride
        )

        # Accumulate softmax probabilities per word index across overlapping windows
        num_labels = len(self.id2label)
        word_probs = np.zeros((len(words), num_labels), dtype=np.float32)
        word_counts = np.zeros(len(words), dtype=np.int32)

        for win in windows:
            if self.backend == "onnx":
                ort_inputs = {
                    "input_ids": np.asarray([win["input_ids"]], dtype=np.int64),
                    "attention_mask": np.asarray([win["attention_mask"]], dtype=np.int64),
                    "bbox": np.asarray([win["bbox"]], dtype=np.int64),
                    "pixel_values": np.asarray([win["pixel_values"]], dtype=np.float32),
                }
                logits = self.session.run(None, ort_inputs)[0][0]
            else:
                with torch.no_grad():
                    out = self.model(
                        input_ids=torch.tensor([win["input_ids"]], dtype=torch.long),
                        attention_mask=torch.tensor([win["attention_mask"]], dtype=torch.long),
                        bbox=torch.tensor([win["bbox"]], dtype=torch.long),
                        pixel_values=torch.tensor(np.asarray([win["pixel_values"]]), dtype=torch.float32),
                    )
                    logits = out.logits[0].cpu().numpy()

            # Softmax
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)

            seen_in_win: set[int] = set()
            for tok_idx, wid in enumerate(win["word_ids"]):
                if wid is None or wid in seen_in_win or wid >= len(words):
                    continue
                seen_in_win.add(wid)
                word_probs[wid] += probs[tok_idx]
                word_counts[wid] += 1

        results: list[dict[str, Any]] = []
        for idx, tok in enumerate(valid_tokens):
            cnt = max(1, int(word_counts[idx]))
            avg_prob = word_probs[idx] / cnt
            best_id = int(np.argmax(avg_prob))
            label = self.id2label.get(best_id, "O")
            results.append({
                **tok,
                "text": words[idx],
                "bbox": boxes[idx],
                "label": label,
                "score": round(float(avg_prob[best_id]), 4),
            })
        return results

    def extract_entities(
        self,
        tokens: list[dict[str, Any]],
        page_image: Image.Image,
        min_score: float = 0.45,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
        """Decode BIO spans into header fields and line-item token predictions."""
        tagged = self.predict_page_tokens(tokens, page_image)
        spans: list[tuple[str, list[str], float]] = []
        cur_ent: Optional[str] = None
        cur_words: list[str] = []
        cur_scores: list[float] = []

        line_tokens: list[dict[str, Any]] = []

        for tok in tagged:
            lbl = tok["label"]
            sc = float(tok["score"])
            if lbl == "O" or sc < min_score:
                if cur_ent and cur_words:
                    spans.append((cur_ent, cur_words, sum(cur_scores) / len(cur_scores)))
                cur_ent, cur_words, cur_scores = None, [], []
                continue

            prefix, _, ent = lbl.partition("-")
            ent_upper = (ent or lbl).upper()
            if ent_upper in LINE_ITEM_ENTITY_TYPES:
                x0, y0, x1, y1 = tok["bbox"]
                line_tokens.append({
                    **tok,
                    "entity": ent_upper,
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                })

            if prefix == "B" or ent_upper != cur_ent:
                if cur_ent and cur_words:
                    spans.append((cur_ent, cur_words, sum(cur_scores) / len(cur_scores)))
                cur_ent, cur_words, cur_scores = ent_upper, [tok["text"]], [sc]
            else:
                cur_words.append(tok["text"])
                cur_scores.append(sc)

        if cur_ent and cur_words:
            spans.append((cur_ent, cur_words, sum(cur_scores) / len(cur_scores)))

        fields: dict[str, Any] = {}
        confidences: dict[str, float] = {}
        for ent_name, span_words, avg_sc in spans:
            schema_field = LAYOUTLM_LABEL_MAP.get(ent_name)
            if not schema_field:
                continue
            val = " ".join(span_words).strip()
            if not val:
                continue
            if schema_field not in fields or avg_sc > confidences.get(schema_field, 0.0):
                fields[schema_field] = val
                confidences[schema_field] = round(avg_sc, 4)

        return fields, line_tokens, confidences


def train_layoutlmv3_cpu(
    train_jsonl: Path,
    val_jsonl: Path,
    labels_json: Path,
    raw_dir: Path,
    output_dir: Path = LAYOUTLMV3_DIR,
    epochs: int = 8,
    batch_size: int = 2,
    grad_accum: int = 4,
    learning_rate: float = 5e-5,
    max_length: int = 512,
    stride: int = 128,
) -> dict[str, Any]:
    """Fine-tune LayoutLMv3 on CPU using per-page images and 512/128 sliding windows."""
    from datasets import Dataset
    from seqeval.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
    from transformers import AutoModelForTokenClassification, AutoProcessor, Trainer, TrainingArguments

    meta = json.loads(labels_json.read_text(encoding="utf-8"))
    labels = meta["labels"]
    label2id = {k: int(v) for k, v in meta["label2id"].items()}
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    base_source = resolve_base_layoutlmv3_source()
    processor = AutoProcessor.from_pretrained(base_source, apply_ocr=False)

    def _encode_split(jsonl_path: Path) -> Dataset:
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        image_cache: dict[str, Image.Image] = {}
        encoded: list[dict[str, Any]] = []
        for row in rows:
            pdf_rel = row["pdf_file"]
            page_num = int(row.get("page", row.get("pages", [1])[0])) - 1
            pdf_path = Path(pdf_rel) if Path(pdf_rel).is_absolute() else (raw_dir / pdf_rel)
            cache_key = f"{pdf_path}:{page_num}"
            if cache_key not in image_cache:
                doc = pymupdf.open(str(pdf_path))
                try:
                    pix = doc[page_num].get_pixmap(dpi=100, alpha=False)
                    image_cache[cache_key] = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                finally:
                    doc.close()

            windows = encode_page_sliding_windows(
                processor=processor,
                image=image_cache[cache_key],
                words=row["words"],
                boxes=row["bboxes"],
                word_labels=row["ner_tags"],
                max_length=max_length,
                stride=stride,
            )
            for w in windows:
                encoded.append({
                    "input_ids": w["input_ids"],
                    "attention_mask": w["attention_mask"],
                    "bbox": w["bbox"],
                    "pixel_values": np.asarray(w["pixel_values"], dtype=np.float32),
                    "labels": w["labels"],
                })
        return Dataset.from_list(encoded)

    train_ds = _encode_split(train_jsonl)
    val_ds = _encode_split(val_jsonl)

    # Compute inverse-sqrt class weights to counter O-token dominance
    all_train_tags = [lbl for row in train_ds for lbl in row["labels"] if lbl != -100]
    counts = np.bincount(all_train_tags, minlength=len(labels))
    weights = np.ones(len(labels), dtype=np.float32)
    total_tok = max(1, len(all_train_tags))
    for c_idx in range(len(labels)):
        if c_idx == 0:
            weights[c_idx] = 0.25
        elif counts[c_idx] > 0:
            weights[c_idx] = min(8.0, float((total_tok / counts[c_idx]) ** 0.25))
        else:
            weights[c_idx] = 1.0

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            lbls = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            w_tensor = torch.tensor(weights, device=logits.device, dtype=logits.dtype)
            loss_fn = torch.nn.CrossEntropyLoss(weight=w_tensor, ignore_index=-100)
            loss = loss_fn(logits.view(-1, len(labels)), lbls.view(-1))
            return (loss, outputs) if return_outputs else loss

    model = AutoModelForTokenClassification.from_pretrained(
        base_source,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    def _compute_metrics(eval_pred):
        logits, lbls = eval_pred
        preds = np.argmax(logits, axis=-1)
        true_p, true_l = [], []
        for p_seq, l_seq in zip(preds, lbls):
            sp, sl = [], []
            for p_id, l_id in zip(p_seq, l_seq):
                if l_id == -100:
                    continue
                sp.append(id2label[int(p_id)])
                sl.append(id2label[int(l_id)])
            true_p.append(sp)
            true_l.append(sl)
        return {
            "precision": round(float(precision_score(true_l, true_p, zero_division=0)), 4),
            "recall": round(float(recall_score(true_l, true_p, zero_division=0)), 4),
            "f1": round(float(f1_score(true_l, true_p, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(true_l, true_p)), 4),
        }

    ckpt_dir = output_dir / "checkpoints"
    best_dir = output_dir / "best_model"
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        no_cuda=True,
        dataloader_num_workers=0,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_metrics,
    )
    train_res = trainer.train()
    eval_metrics = trainer.evaluate()
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))

    summary = {
        "backend": "pytorch_cpu",
        "base_model": base_source,
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "train_loss": round(float(train_res.training_loss), 4),
        "val_precision": eval_metrics.get("eval_precision", 0.0),
        "val_recall": eval_metrics.get("eval_recall", 0.0),
        "val_f1": eval_metrics.get("eval_f1", 0.0),
        "val_accuracy": eval_metrics.get("eval_accuracy", 0.0),
        "best_model_dir": str(best_dir),
    }
    save_model_metadata("layoutlmv3", summary)
    return summary


def export_layoutlmv3_onnx(
    pytorch_dir: Path = LAYOUTLMV3_DIR / "best_model",
    onnx_fp32_dir: Path = LAYOUTLMV3_DIR / "onnx_fp32",
    onnx_int8_dir: Path = LAYOUTLMV3_DIR / "onnx_int8",
    quantize_int8: bool = True,
) -> dict[str, Any]:
    """Export PyTorch LayoutLMv3 checkpoint to ONNX FP32 and optionally INT8."""
    from optimum.onnxruntime import ORTModelForTokenClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import AutoProcessor

    onnx_fp32_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(str(pytorch_dir), apply_ocr=False)
    ort_model = ORTModelForTokenClassification.from_pretrained(str(pytorch_dir), export=True)
    ort_model.save_pretrained(str(onnx_fp32_dir))
    processor.save_pretrained(str(onnx_fp32_dir))

    result = {"onnx_fp32_dir": str(onnx_fp32_dir), "onnx_int8_dir": None}
    if quantize_int8:
        onnx_int8_dir.mkdir(parents=True, exist_ok=True)
        processor.save_pretrained(str(onnx_int8_dir))
        quantizer = ORTQuantizer.from_pretrained(str(onnx_fp32_dir))
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=str(onnx_int8_dir), quantization_config=qconfig)
        result["onnx_int8_dir"] = str(onnx_int8_dir)
    return result
