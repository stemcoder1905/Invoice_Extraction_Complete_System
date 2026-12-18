import json
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup

torch.set_num_threads(os.cpu_count() or 4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_PATH = Path("training_data/train.jsonl")
VAL_PATH = Path("training_data/val.jsonl")
LABELS_PATH = Path("training_data/labels.json")
PORTABLE_DIR = Path("models/invoice_ner_portable")


def pick_base_checkpoint() -> str:
    for candidate in [
        PORTABLE_DIR,
        Path("models/lilt_best_pt"),
        Path("models/lilt_invoice_finetuned/checkpoint-385"),
        Path("layoutlmv3_customs_cpu_ckpt/best_model"),
    ]:
        if candidate.exists() and any(candidate.glob("*.safetensors")) or any(candidate.glob("pytorch_model.bin")):
            return str(candidate)
    return "SCUT-DLVCLab/lilt-roberta-en-base"


class InvoiceNERDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, label2id: dict, max_len: int = 512):
        self.samples = []
        raw_lines = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for row in raw_lines:
            words = row["words"]
            boxes = row["bboxes"]
            tags = row["ner_tags"]
            enc = tokenizer(
                words,
                boxes=boxes,
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            aligned_boxes, aligned_labels = [], []
            prev_wid = None
            for wid in word_ids:
                if wid is None:
                    aligned_boxes.append([0, 0, 0, 0])
                    aligned_labels.append(-100)
                else:
                    aligned_boxes.append([max(0, min(1000, int(v))) for v in boxes[wid]])
                    raw_tag = tags[wid]
                    tag_id = raw_tag if isinstance(raw_tag, int) else label2id.get(raw_tag, 0)
                    aligned_labels.append(tag_id if wid != prev_wid else -100)
                prev_wid = wid
            self.samples.append({
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "bbox": torch.tensor(aligned_boxes, dtype=torch.long),
                "labels": torch.tensor(aligned_labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


@torch.no_grad()
def evaluate(model, val_loader) -> tuple[float, float]:
    model.eval()
    total_loss, correct_entity, total_entity = 0.0, 0, 0
    for batch in val_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch)
        total_loss += out.loss.item()
        preds = out.logits.argmax(dim=-1)
        labels = batch["labels"]
        entity_mask = labels > 0
        correct_entity += (preds[entity_mask] == labels[entity_mask]).sum().item()
        total_entity += entity_mask.sum().item()
    model.train()
    entity_acc = (correct_entity / total_entity) if total_entity else 0.0
    return total_loss / max(1, len(val_loader)), entity_acc


def main():
    labels_list = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"]
    label2id = {lbl: i for i, lbl in enumerate(labels_list)}
    id2label = {i: lbl for i, lbl in enumerate(labels_list)}

    ckpt = pick_base_checkpoint()
    print(f"Resuming from checkpoint: {ckpt} | Device: {DEVICE} | Labels: {len(labels_list)}")

    tokenizer = AutoTokenizer.from_pretrained(ckpt, fix_mistral_regex=True)
    model = AutoModelForTokenClassification.from_pretrained(
        ckpt, num_labels=len(labels_list), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
    ).to(DEVICE)

    train_ds = InvoiceNERDataset(TRAIN_PATH, tokenizer, label2id)
    val_ds = InvoiceNERDataset(VAL_PATH, tokenizer, label2id)
    print(f"Loaded {len(train_ds)} train samples & {len(val_ds)} val samples")

    batch_size = 8 if DEVICE.type == "cuda" else 4
    epochs = 20 if DEVICE.type == "cuda" else 2
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=5, num_training_steps=len(train_loader) * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_val_loss = float("inf")
    model.train()
    for epoch in range(1, epochs + 1):
        tr_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], bbox=batch["bbox"])
                w = torch.tensor([0.15] + [3.0] * (len(labels_list) - 1), device=DEVICE)
                loss = torch.nn.functional.cross_entropy(out.logits.view(-1, len(labels_list)), batch["labels"].view(-1), weight=w, ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss += loss.item()

        val_loss, entity_acc = evaluate(model, val_loader)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {tr_loss / len(train_loader):.4f} | Val Loss: {val_loss:.4f} | Entity Token Acc: {entity_acc:.2%}")
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            PORTABLE_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(PORTABLE_DIR)
            tokenizer.save_pretrained(PORTABLE_DIR)
            print(f"  --> Saved best portable checkpoint to {PORTABLE_DIR} (Val Loss: {val_loss:.4f})")


if __name__ == "__main__":
    main()


