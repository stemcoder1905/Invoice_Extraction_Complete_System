import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from main_pipeline import HeadlessInvoicePipeline, OUTPUT_FOLDER


def get_targets() -> list[Path]:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1]).expanduser()
        if not p.exists():
            print(f"Path does not exist: {p}")
            return []
        if p.is_dir():
            return sorted(
                (item for item in p.iterdir() if item.is_file() and item.suffix.lower() == ".pdf"),
                key=lambda item: item.name.lower(),
            )
        if p.is_file() and p.suffix.lower() == ".pdf":
            return [p]
        print(f"Not a PDF file: {p}")
        return []
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(
        title="Select Commercial Invoice PDF(s)",
        filetypes=[("PDF files", "*.pdf")],
    )
    root.destroy()
    return [Path(f) for f in files]


def main():
    pdf_files = get_targets()
    if not pdf_files:
        print("No files selected.")
        return

    pipeline = HeadlessInvoicePipeline()
    all_results = []
    for pdf_path in pdf_files:
        try:
            res = pipeline.process_file(str(pdf_path))
            out_file = OUTPUT_FOLDER / f"{pdf_path.stem}_result.json"
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            records = [
                invoice.get("data", invoice)
                for invoice in res.get("invoices", [])
            ]
            all_results.append({"file": pdf_path.name, "invoices": records})
            print(f"\n=== {pdf_path.name} ({res.get('processing_time_ms', 0)} ms) ===")
            print(json.dumps(records, indent=2, ensure_ascii=False))
        except Exception as exc:
            print(f"\n=== {pdf_path.name}: failed ===")
            print(f"{type(exc).__name__}: {exc}")
            all_results.append({"file": pdf_path.name, "error": f"{type(exc).__name__}: {exc}"})

    (OUTPUT_FOLDER / "batch_combined.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
