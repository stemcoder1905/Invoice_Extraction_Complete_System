"""
Invoice audit V2: field-level statuses, visual-line context, duplicate flags,
per-file CSV checkpoints, and resume support.

Run from project root:
  python generate_label_audit.py --max-files 5
  python generate_label_audit.py

Optional:
  python generate_label_audit.py --redo
  python generate_label_audit.py --skip-json "filename_result.json"

Only reads outputs/ and raw_invoices/. Writes training_data/label_audit.csv.
Does not modify train.jsonl, val.jsonl, labels.json, PDFs, or output JSON files.
"""
import argparse, csv, hashlib, json, re, shutil, sys, time
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

try:
    from step1_ocr_reader import extract_document_tokens
    IMPORT_ERROR = ""
except Exception as exc:
    extract_document_tokens = None
    IMPORT_ERROR = str(exc)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
RAW = ROOT / "raw_invoices"
TRAIN = ROOT / "training_data"
CSV_FILE = TRAIN / "label_audit.csv"
TMP_FILE = TRAIN / "label_audit.tmp.csv"
RECOVERY_FILE = TRAIN / "label_audit_recovery.csv"
RECOVERY_TMP_FILE = TRAIN / "label_audit_recovery.tmp.csv"
BACKUP = TRAIN / "label_audit_v1_backup.csv"

FIELDS = ["invoice_number", "invoice_date", "invoice_value", "po_number", "currency", "country_of_origin"]
REQUIRED = {"invoice_number", "invoice_date", "invoice_value", "currency"}
LABELS = {
 "invoice_number": re.compile(r"\b(invoice\s*(?:no\.?|number|#)|inv\.?\s*no\.?)\b", re.I),
 "invoice_date": re.compile(r"\b(invoice\s*date|date\s*of\s*invoice|inv\.?\s*date)\b", re.I),
 "invoice_value": re.compile(r"\b(grand\s*total|invoice\s*total|total\s*invoice\s*value|total\s*amount|amount\s*due|total\s*value)\b", re.I),
 "po_number": re.compile(r"\b(purchase\s*order|p\.?\s*o\.?\s*(?:no\.?|number|#))\b", re.I),
 "currency": re.compile(r"\b(currency|invoice\s*currency|total\s*in)\b", re.I),
 "country_of_origin": re.compile(r"\b(country\s*of\s*origin|origin\s*of\s*goods|made\s*in)\b", re.I),
}
CURRENCIES = {"USD","EUR","GBP","INR","CNY","JPY","AUD","CAD","CHF","SGD","HKD","AED","SAR","THB","MYR","KRW","VND","IDR","NZD","SEK","NOK","DKK","PLN","CZK","ZAR","BRL","MXN"}
COUNTRIES = {"CN":"CHINA","PRC":"CHINA","TW":"TAIWAN","US":"UNITED STATES","USA":"UNITED STATES","UK":"UNITED KINGDOM","DE":"GERMANY","KR":"SOUTH KOREA","VN":"VIETNAM","AU":"AUSTRALIA","BE":"BELGIUM","IN":"INDIA","JP":"JAPAN","MY":"MALAYSIA"}
BAD_COUNTRIES = {"NOCLASS","ONLY","TEMDETAIL","QUALCOMM","MADEIN","CONSIGNEE","CONSIGNOR","BUYER","SELLER","QUANTITY"}

def clean(v):
    return re.sub(r"\s+", " ", str(v)).strip() if v is not None else ""
def compact(v):
    return re.sub(r"[^A-Z0-9]", "", clean(v).upper())
def number(v):
    try:
        return Decimal(re.sub(r"^[^\d\-]+", "", clean(v).replace(",", "").replace(" ", "")))
    except (InvalidOperation, ValueError):
        return None
def digits(v):
    return re.sub(r"\D", "", clean(v))

def records(payload):
    if not isinstance(payload, dict): return []
    name = payload.get("file_name") or payload.get("pdf_name") or ""
    invs = payload.get("invoices")
    if isinstance(invs, list):
        return [(name, x.get("data", x)) for x in invs if isinstance(x, dict) and isinstance(x.get("data", x), dict)]
    data = payload.get("data", payload)
    return [(name, data)] if isinstance(data, dict) else []

def make_pdf_index():
    idx = defaultdict(list)
    for p in RAW.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".pdf": idx[p.name.lower()].append(p)
    return idx

def match_pdf(jpath, source, idx):
    names = [Path(source).name] if source else []
    stem = jpath.stem
    for suffix in ("_result","_output","_extracted","_full"):
        if stem.lower().endswith(suffix): stem = stem[:-len(suffix)]
    names.append(stem + ".pdf")
    for name in dict.fromkeys(names):
        hits = idx.get(name.lower(), [])
        if len(hits) == 1: return hits[0], ""
        if len(hits) > 1: return None, f"Ambiguous PDF filename ({len(hits)} matches): {name}"
    return None, f"No matching PDF found for {jpath.name}"

def read_pdf(pdf):
    pages = extract_document_tokens(str(pdf), use_cache=True)
    lines, sources = [], []
    for page in pages:
        sources.append(page.get("source", "unknown"))
        toks = []
        for t in page.get("tokens", []) or []:
            txt = clean(t.get("text"))
            b = t.get("bbox") or t.get("box") or [0,0,0,0]
            if txt: toks.append((float(b[1]) if len(b)==4 else 0, float(b[0]) if len(b)==4 else 0, txt))
        toks.sort()
        page_lines = []
        for y, x, txt in toks:
            if not page_lines or abs(y - page_lines[-1][0]) > 14:
                page_lines.append([y, [(x, txt)]])
            else:
                page_lines[-1][1].append((x, txt))
        for _, parts in page_lines:
            lines.append(" ".join(v for _, v in sorted(parts)))
    return "\n".join(lines), lines, sorted(set(sources))

def check_field(field, value, lines, text):
    value = clean(value)
    if not value:
        return ("MISSING", "Missing from JSON") if field in REQUIRED else ("NOT_PROVIDED", "Optional field absent")
    if not text.strip(): return "CONTEXT_REVIEW", "No readable PDF text"
    label = LABELS[field]
    context_lines = []
    for i, line in enumerate(lines):
        if label.search(line):
            context_lines.extend(lines[i:i+3])
    context = "\n".join(context_lines)
    if field == "invoice_value":
        target = number(value)
        if target is None: return "CONTEXT_REVIEW", "Value is not numeric"
        nums = [number(x) for x in re.findall(r"(?<![A-Z0-9])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,4})?(?![A-Z0-9])", context)]
        if target in nums: return "MATCHED", "Exact amount near total label"
        all_nums = [number(x) for x in re.findall(r"(?<![A-Z0-9])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,4})?(?![A-Z0-9])", text)]
        return ("CONTEXT_REVIEW", "Amount appears, but not near total label") if target in all_nums else ("MISMATCH", "Amount not found in PDF")
    if field in {"invoice_number","po_number"}:
        target = compact(value)
        if len(target) < 4: return "CONTEXT_REVIEW", "Value too short to compare safely"
        if target in compact(context): return "MATCHED", "Value near corresponding label"
        return ("CONTEXT_REVIEW", "Value appears but label association is uncertain") if target in compact(text) else ("MISMATCH", "Value not found in PDF")
    if field == "invoice_date":
        target = digits(value)
        if len(target) < 6: return "CONTEXT_REVIEW", "Date format not confidently parseable"
        if target in digits(context): return "MATCHED", "Date near invoice-date label"
        return ("CONTEXT_REVIEW", "Date appears but label association is uncertain") if target in digits(text) else ("MISMATCH", "Date not found after digit normalization")
    if field == "currency":
        target = value.upper()
        if target not in CURRENCIES: return "CONTEXT_REVIEW", "Unrecognized currency code"
        rx = rf"(?<![A-Z]){re.escape(target)}(?![A-Z])"
        if re.search(rx, context.upper()): return "MATCHED", "Currency near currency label"
        return ("CONTEXT_REVIEW", "Currency appears but context is uncertain") if re.search(rx,text.upper()) else ("MISMATCH","Currency not found in PDF")
    if field == "country_of_origin":
        target = value.upper()
        if target in BAD_COUNTRIES: return "CONTEXT_REVIEW", "Extracted value does not look like a country"
        target = COUNTRIES.get(target, target)
        aliases = {target} | {k for k,v in COUNTRIES.items() if v == target}
        if any(re.search(rf"(?<![A-Z]){re.escape(a)}(?![A-Z])",context.upper()) for a in aliases): return "MATCHED","Country near origin label"
        if any(re.search(rf"(?<![A-Z]){re.escape(a)}(?![A-Z])",text.upper()) for a in aliases): return "CONTEXT_REVIEW","Country appears but origin context is uncertain"
        return "MISMATCH","Country not found in PDF"
    return "CONTEXT_REVIEW","No comparison rule"

def pdf_hash(pdf):
    h = hashlib.sha256()
    try:
        with pdf.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
        return h.hexdigest()[:16]
    except Exception: return ""

def cols():
    return ["source_json","pdf_name","pdf_sha256_short","invoice_number","invoice_date","invoice_value","po_number","currency","country_of_origin"] + [f"{f}_status" for f in FIELDS] + ["line_items_count","line_items_verified","duplicate_flag","review_status","mismatch_fields","verification_notes","processing_seconds"]

def _write_csv_temp(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols())
        writer.writeheader()
        writer.writerows(rows)
        f.flush()


def save(rows):
    """Save a checkpoint; if Excel locks the main CSV, write a recovery CSV."""
    TRAIN.mkdir(parents=True, exist_ok=True)

    # If a previous run had to use the recovery file, keep checkpointing there
    # until the main CSV becomes available again.
    if RECOVERY_FILE.exists():
        try:
            _write_csv_temp(RECOVERY_TMP_FILE, rows)
            RECOVERY_TMP_FILE.replace(RECOVERY_FILE)
            print(f"Checkpoint saved to recovery file: {RECOVERY_FILE}", flush=True)
            return
        except PermissionError:
            raise PermissionError(
                f"Both audit CSV files are locked. Close Excel/VS Code previews: "
                f"{CSV_FILE} and {RECOVERY_FILE}"
            )

    _write_csv_temp(TMP_FILE, rows)
    try:
        # Retry briefly because Windows may release a file lock moments later.
        last_error = None
        for attempt in range(5):
            try:
                TMP_FILE.replace(CSV_FILE)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(1)

        # Do not lose completed audit rows if Excel or another program keeps
        # label_audit.csv locked. Preserve the complete checkpoint separately.
        _write_csv_temp(RECOVERY_TMP_FILE, rows)
        RECOVERY_TMP_FILE.replace(RECOVERY_FILE)
        print(
            "WARNING: label_audit.csv is locked. The latest checkpoint was "
            f"saved safely to: {RECOVERY_FILE}. Close the CSV before the next run.",
            flush=True,
        )
    finally:
        # A leftover temp file is harmless, but remove it when possible.
        try:
            if TMP_FILE.exists():
                TMP_FILE.unlink()
        except OSError:
            pass


def load_checkpoint():
    # Recovery is the newest authoritative checkpoint if the main CSV was locked.
    checkpoint_file = RECOVERY_FILE if RECOVERY_FILE.exists() else CSV_FILE
    if not checkpoint_file.exists(): return [],set()
    try:
        with checkpoint_file.open("r",newline="",encoding="utf-8-sig") as f:
            r=csv.DictReader(f)
            if not r.fieldnames or "invoice_number_status" not in r.fieldnames:
                if not BACKUP.exists(): shutil.copy2(checkpoint_file,BACKUP)
                print(f"Previous CSV backed up to {BACKUP}")
                return [],set()
            rows=list(r)
        return rows,{x.get("source_json","") for x in rows if x.get("source_json")}
    except Exception as e:
        print(f"Could not load old checkpoint: {e}")
        return [],set()

def audit_one(jpath, rel, idx):
    try:
        with jpath.open("r",encoding="utf-8-sig") as f: payload=json.load(f)
    except Exception as e:
        return [{"source_json":rel,"review_status":"REVIEW","line_items_verified":"NO","mismatch_fields":"json_file","verification_notes":f"JSON parse error: {e}"}]
    output=[]
    for source,data in records(payload):
        notes=[]; statuses={}; vals={}; pdf,note=match_pdf(jpath,source,idx)
        if note: notes.append(note)
        try:
            if pdf: text,lines,sources=read_pdf(pdf); phash=pdf_hash(pdf); notes.append("PDF source: "+", ".join(sources))
            else: text,lines,phash="",[],""
        except Exception as e:
            text,lines,phash="",[],""; notes.append(f"PDF extraction error: {type(e).__name__}: {e}")
        for field in FIELDS:
            vals[field]=clean(data.get(field))
            statuses[field],why=check_field(field,data.get(field),lines,text)
            notes.append(f"{field}: {why}")
        items=data.get("line_items") or []
        count=len(items) if isinstance(items,list) else 0
        notes.append(f"{count} line item(s) present; line items have not been independently verified." if count else "No line items returned; confirm against the original invoice.")
        required_ok=all(statuses[f]=="MATCHED" for f in REQUIRED)
        provided_ok=all(s in {"MATCHED","NOT_PROVIDED"} for s in statuses.values())
        status="CONTEXT_REVIEW" if pdf and required_ok and provided_ok and count==0 else "REVIEW"
        row={"source_json":rel,"pdf_name":pdf.name if pdf else (Path(source).name if source else ""),"pdf_sha256_short":phash,**vals,"line_items_count":count,"line_items_verified":"NO","duplicate_flag":"CHECK","review_status":status,"mismatch_fields":"; ".join(f"{k}={v}" for k,v in statuses.items() if v in {"MISSING","MISMATCH","CONTEXT_REVIEW"}),"verification_notes":" ".join(notes),"processing_seconds":""}
        for f,s in statuses.items(): row[f"{f}_status"]=s
        output.append(row)
    return output

def flag_duplicates(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        inv=compact(r.get("invoice_number",""))
        ph=r.get("pdf_sha256_short","")
        if inv: groups["INV:"+inv].append(i)
        if ph: groups["PDF:"+ph].append(i)
    for group in groups.values():
        if len(group)>1:
            for i in group:
                rows[i]["duplicate_flag"]="POSSIBLE_DUPLICATE"
                rows[i]["verification_notes"]=(rows[i].get("verification_notes","")+" Possible duplicate; manually compare signed/original copies.").strip()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--max-files",type=int,default=0)
    ap.add_argument("--skip-json",action="append",default=[])
    ap.add_argument("--redo",action="store_true")
    args=ap.parse_args()
    if not OUT.exists(): sys.exit(f"Missing folder: {OUT}")
    if not RAW.exists(): sys.exit(f"Missing folder: {RAW}")
    if extract_document_tokens is None: sys.exit("step1_ocr_reader import failed: "+IMPORT_ERROR)
    files=sorted(OUT.rglob("*.json"))
    rows,done=([],set()) if args.redo else load_checkpoint()
    idx=make_pdf_index(); pending=[]
    for p in files:
        rel=str(p.relative_to(OUT))
        if any(s.lower() in p.name.lower() for s in args.skip_json): continue
        if rel not in done: pending.append((p,rel))
    if args.max_files>0: pending=pending[:args.max_files]
    print(f"JSON files: {len(files)} | checkpointed: {len(done)} | this run: {len(pending)}")
    print("Persistent page-level OCR cache: ENABLED (training_data/ocr_cache)", flush=True)
    if not pending: print("No pending files. Use --redo to rebuild."); return
    save(rows)
    try:
        for i,(p,rel) in enumerate(pending,1):
            t=time.time(); print(f"[{i}/{len(pending)}] START {p.name}",flush=True)
            new=audit_one(p,rel,idx); elapsed=round(time.time()-t,2)
            for r in new: r["processing_seconds"]=elapsed
            rows.extend(new); done.add(rel); flag_duplicates(rows); save(rows)
            print(f"[{i}/{len(pending)}] SAVED ({elapsed}s), CSV records={len(rows)}",flush=True)
    except KeyboardInterrupt:
        save(rows); print("\nStopped safely; completed files are saved. Rerun to resume."); return
    final_csv = RECOVERY_FILE if RECOVERY_FILE.exists() else CSV_FILE
    print(f"\nCompleted. CSV: {final_csv}")
    print("Field statuses are evidence checks, not guaranteed ground truth. Line items remain unverified.")

if __name__=="__main__": main()
