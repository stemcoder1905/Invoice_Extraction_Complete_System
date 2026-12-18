"""Traditional ML token/sequence models: LightGBM, XGBoost, RandomForest, LogReg, CRF."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Optional
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

from src.ml.features import FEATURE_VERSION, extract_token_features, token_to_crf_dict
from src.ml.model_manager import (
    CRF_DIR,
    LIGHTGBM_DIR,
    MODELS_ROOT,
    MissingModelWeightsError,
    resolve_lightgbm_extractor,
    save_model_metadata,
)

HEADER_ENTITY_MAP = {
    "INVOICE_NUMBER": "invoice_number",
    "INVOICE_DATE": "invoice_date",
    "DUE_DATE": "due_date",
    "INVOICE_VALUE": "invoice_value",
    "SUBTOTAL": "subtotal",
    "TAX_AMOUNT": "tax_amount",
    "DISCOUNT": "discount",
    "PO_NUMBER": "po_number",
    "PURCHASE_ORDER_NUMBER": "po_number",
    "REFERENCE_NUMBER": "reference_number",
    "CURRENCY": "currency",
    "CONSIGNOR_NAME": "consignor_name",
    "CONSIGNOR_ADDRESS": "consignor_address",
    "CONSIGNEE_NAME": "consignee_name",
    "CONSIGNEE_ADDRESS": "consignee_address",
    "BUYER_NAME": "buyer_name",
    "SELLER_NAME": "seller_name",
    "NUMBER_OF_PACKAGES": "packages_count",
    "PACKAGES_COUNT": "packages_count",
    "GROSS_WEIGHT": "gross_weight",
    "NET_WEIGHT": "net_weight",
    "INCOTERMS": "incoterms",
    "COUNTRY_OF_ORIGIN": "country_of_origin",
    "ECCN": "eccn",
    "CONTAINER_NUMBER": "container_number",
    "HS_CODE": "hs_code",
    "CBM": "cbm",
    "FREIGHT_CHARGES": "freight_charges",
    "TRACKING_ID": "tracking_id",
}

LINE_ITEM_ENTITIES = {
    "ITEM_NO", "ITEM_CODE", "PRODUCT_CODE", "PART_NUMBER", "ITEM_DESCRIPTION",
    "HS_CODE", "QUANTITY", "UOM", "UNIT", "UNIT_PRICE", "ITEM_DISC", "TAX",
    "ITEM_VALUE", "AMOUNT",
}


class LightGBMTokenExtractor:
    """Consistent LightGBM .txt + JSON metadata token extractor (no sys.meta_path hacks)."""

    def __init__(self, model_path: Optional[Path] = None, meta_path: Optional[Path] = None, require_weights: bool = False):
        if model_path is None or meta_path is None:
            model_path, meta_path = resolve_lightgbm_extractor()
        if model_path is None or meta_path is None:
            if require_weights:
                raise MissingModelWeightsError("LightGBM token extractor weights/meta not found.")
            self.available = False
            self.booster = None
            return

        model_text = model_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        self.booster = lgb.Booster(model_str=model_text)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.compact_to_orig = {int(k): int(v) for k, v in meta["compact_to_orig"].items()}
        self.id2label = {int(k): v for k, v in meta["id2label"].items()}
        self.available = True

    def predict_page_tokens(
        self,
        tokens: list[dict[str, Any]],
        min_score: float = 0.25,
    ) -> list[dict[str, Any]]:
        if not self.available or not tokens:
            return []

        words = [t["text"] for t in tokens if t.get("text")]
        boxes = [t.get("bbox") or t.get("box") or [0, 0, 0, 0] for t in tokens if t.get("text")]
        if not words:
            return []

        X = extract_token_features(words, boxes)
        probs = self.booster.predict(X)
        out: list[dict[str, Any]] = []
        valid_tokens = [t for t in tokens if t.get("text")]
        for idx, tok in enumerate(valid_tokens):
            row_probs = probs[idx]
            best_c = int(np.argmax(row_probs))
            best_score = float(row_probs[best_c])
            orig_id = self.compact_to_orig.get(best_c, 0)
            label = self.id2label.get(orig_id, "O")
            if best_score < min_score:
                label = "O"
            x0, y0, x1, y1 = boxes[idx]
            out.append({
                **tok,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "label": label,
                "score": round(best_score, 4),
            })
        return out

    def extract_entities(
        self,
        tokens: list[dict[str, Any]],
        min_score: float = 0.28,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
        tagged = self.predict_page_tokens(tokens, min_score=min_score)
        header_groups: dict[str, list[dict[str, Any]]] = {}
        line_tokens: list[dict[str, Any]] = []

        for tok in tagged:
            lbl = tok["label"]
            if lbl == "O":
                continue
            ent = lbl.replace("B-", "").replace("I-", "").upper()
            if ent in LINE_ITEM_ENTITIES:
                line_tokens.append({**tok, "entity": ent})
            schema_field = HEADER_ENTITY_MAP.get(ent)
            if schema_field:
                header_groups.setdefault(schema_field, []).append(tok)

        fields: dict[str, Any] = {}
        confidences: dict[str, float] = {}
        single_token_fields = {
            "invoice_number", "invoice_date", "due_date", "po_number",
            "currency", "incoterms", "eccn", "container_number",
        }
        for field, toks in header_groups.items():
            toks.sort(key=lambda t: (t.get("page", 1), t["y0"], t["x0"]))
            if field in single_token_fields:
                best_t = max(toks, key=lambda t: (t.get("page", 1) == 1, t["score"]))
                fields[field] = best_t["text"].strip()
                confidences[field] = float(best_t["score"])
            else:
                dedup: list[str] = []
                for t in toks:
                    if not dedup or dedup[-1].lower() != t["text"].lower():
                        dedup.append(t["text"])
                fields[field] = " ".join(dedup[:12]).strip()
                confidences[field] = round(sum(t["score"] for t in toks) / len(toks), 4)

        return fields, line_tokens, confidences


def load_jsonl_features(jsonl_path: Path) -> tuple[np.ndarray, np.ndarray, list[list[dict]], list[list[str]], dict[int, str]]:
    """Load token features and sequence data from a JSONL split."""
    X_list, y_list = [], []
    crf_X, crf_y = [], []
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in rows:
        words = rec["words"]
        boxes = rec["bboxes"]
        tags = rec["ner_tags"]
        if not words:
            continue
        X_list.append(extract_token_features(words, boxes))
        y_list.extend(tags)
        crf_X.append([token_to_crf_dict(words, boxes, i) for i in range(len(words))])
        crf_y.append([str(t) for t in tags])
    X = np.vstack(X_list) if X_list else np.zeros((0, 354), dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y, crf_X, crf_y


def train_and_compare_traditional_models(
    train_jsonl: Path,
    val_jsonl: Path,
    labels_json: Path,
    save_best_lightgbm: bool = True,
) -> list[dict[str, Any]]:
    """Train and benchmark LightGBM, XGBoost, RandomForest, LogisticRegression, and CRF."""
    meta = json.loads(labels_json.read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    X_train, y_train, crf_X_tr, crf_y_tr = load_jsonl_features(train_jsonl)
    X_val, y_val, crf_X_va, crf_y_va = load_jsonl_features(val_jsonl)

    present = sorted(np.unique(np.concatenate([y_train, y_val])).tolist())
    orig_to_c = {orig: idx for idx, orig in enumerate(present)}
    c_to_orig = {idx: orig for idx, orig in enumerate(present)}
    y_tr_c = np.array([orig_to_c[y] for y in y_train], dtype=np.int32)
    y_va_c = np.array([orig_to_c[y] for y in y_val], dtype=np.int32)

    counts = np.bincount(y_tr_c, minlength=len(present))
    weights = {c: (len(y_tr_c) / max(1, counts[c])) ** 0.35 for c in range(len(present))}
    sample_w = np.array([weights[y] for y in y_tr_c], dtype=np.float32)

    results: list[dict[str, Any]] = []

    def _score_preds(name: str, y_true_orig: np.ndarray, y_pred_orig: np.ndarray, infer_ms: float, mem_mb: float) -> dict[str, Any]:
        non_o = (y_true_orig != 0) | (y_pred_orig != 0)
        p = precision_score(y_true_orig[non_o], y_pred_orig[non_o], average="micro", zero_division=0) if np.any(non_o) else 0.0
        r = recall_score(y_true_orig[non_o], y_pred_orig[non_o], average="micro", zero_division=0) if np.any(non_o) else 0.0
        f1_micro = f1_score(y_true_orig[non_o], y_pred_orig[non_o], average="micro", zero_division=0) if np.any(non_o) else 0.0
        f1_macro = f1_score(y_true_orig[non_o], y_pred_orig[non_o], average="macro", zero_division=0) if np.any(non_o) else 0.0
        return {
            "model": name,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "entity_micro_f1": round(float(f1_micro), 4),
            "entity_macro_f1": round(float(f1_macro), 4),
            "val_inference_ms": round(infer_ms, 2),
            "peak_memory_mb": round(mem_mb, 2),
        }

    # 1. LightGBM
    lgbm_cls = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(present),
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    lgbm_cls.fit(
        X_train, y_tr_c,
        sample_weight=sample_w,
        eval_set=[(X_val, y_va_c)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    tracemalloc.start()
    t0 = time.perf_counter()
    preds_lgb = np.array([c_to_orig[p] for p in lgbm_cls.predict(X_val)], dtype=np.int32)
    dt_lgb = (time.perf_counter() - t0) * 1000
    _, peak_lgb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results.append(_score_preds("LightGBM", y_val, preds_lgb, dt_lgb, peak_lgb / (1024 * 1024)))

    if save_best_lightgbm:
        LIGHTGBM_DIR.mkdir(parents=True, exist_ok=True)
        model_txt = LIGHTGBM_DIR / "token_extractor.txt"
        meta_json = LIGHTGBM_DIR / "token_extractor_meta.json"
        lgbm_cls.booster_.save_model(str(model_txt))
        meta_payload = {
            "feature_version": FEATURE_VERSION,
            "num_features": int(X_train.shape[1]),
            "compact_to_orig": {str(k): int(v) for k, v in c_to_orig.items()},
            "id2label": {str(k): v for k, v in id2label.items()},
        }
        meta_json.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        # Also mirror to canonical models/lgbm_booster.txt + lgbm_meta.json
        lgbm_cls.booster_.save_model(str(MODELS_ROOT / "lgbm_booster.txt"))
        (MODELS_ROOT / "lgbm_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        save_model_metadata("lightgbm_extractor", results[-1])

    # 2. XGBoost
    try:
        import xgboost as xgb
        xgb_cls = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=4,
            random_state=42,
        )
        xgb_cls.fit(X_train, y_tr_c, sample_weight=sample_w)
        tracemalloc.start()
        t0 = time.perf_counter()
        preds_xgb = np.array([c_to_orig[int(p)] for p in xgb_cls.predict(X_val)], dtype=np.int32)
        dt_xgb = (time.perf_counter() - t0) * 1000
        _, peak_xgb = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results.append(_score_preds("XGBoost", y_val, preds_xgb, dt_xgb, peak_xgb / (1024 * 1024)))
    except Exception as exc:
        results.append({"model": "XGBoost", "error": str(exc)})

    # 3. RandomForest
    rf_cls = RandomForestClassifier(n_estimators=120, max_depth=18, class_weight="balanced_subsample", n_jobs=4, random_state=42)
    rf_cls.fit(X_train, y_tr_c)
    tracemalloc.start()
    t0 = time.perf_counter()
    preds_rf = np.array([c_to_orig[int(p)] for p in rf_cls.predict(X_val)], dtype=np.int32)
    dt_rf = (time.perf_counter() - t0) * 1000
    _, peak_rf = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results.append(_score_preds("RandomForest", y_val, preds_rf, dt_rf, peak_rf / (1024 * 1024)))

    # 4. LogisticRegression
    lr_cls = LogisticRegression(max_iter=300, class_weight="balanced", n_jobs=4)
    lr_cls.fit(X_train, y_tr_c)
    tracemalloc.start()
    t0 = time.perf_counter()
    preds_lr = np.array([c_to_orig[int(p)] for p in lr_cls.predict(X_val)], dtype=np.int32)
    dt_lr = (time.perf_counter() - t0) * 1000
    _, peak_lr = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results.append(_score_preds("LogisticRegression", y_val, preds_lr, dt_lr, peak_lr / (1024 * 1024)))

    # 5. CRF
    try:
        import sklearn_crfsuite
        crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=80, all_possible_transitions=True)
        crf.fit(crf_X_tr, crf_y_tr)
        tracemalloc.start()
        t0 = time.perf_counter()
        crf_pred_seqs = crf.predict(crf_X_va)
        dt_crf = (time.perf_counter() - t0) * 1000
        _, peak_crf = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        preds_crf = np.array([int(lbl) for seq in crf_pred_seqs for lbl in seq], dtype=np.int32)
        results.append(_score_preds("CRF", y_val, preds_crf, dt_crf, peak_crf / (1024 * 1024)))
        CRF_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": crf, "id2label": id2label}, CRF_DIR / "invoice_crf.joblib")
    except Exception as exc:
        results.append({"model": "CRF", "error": str(exc)})

    return results
