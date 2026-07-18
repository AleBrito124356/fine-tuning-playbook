#!/usr/bin/env python
"""Convert raw Q&A data (CSV or JSON/JSONL) into chat-format JSONL for SFT.

Pipeline:
    1. Load rows: CSV columns `question`, `ideal_answer` (or `answer`),
       optional `product_area` — or JSON/JSONL objects with the same keys.
    2. Drop exact duplicates (normalized question text).
    3. Drop near-duplicates (difflib SequenceMatcher over normalized questions).
    4. Filter rows that are too short or too long.
    5. Shuffle, split train/val, write {"messages": [...]} JSONL + stats.json.

The default output stores only the `messages` list — the tokenizer applies the
model's chat template at training time, which is the safest path. Pass
--template chatml|llama3 to additionally render a raw `text` field if you need
pre-templated strings for a different trainer.

Usage:
    python src/prepare_dataset.py data/example_raw.csv --outdir data/processed
    python src/prepare_dataset.py data/pairs.jsonl --val-ratio 0.15 --template llama3
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import re
import sys
from pathlib import Path

DEFAULT_SYSTEM = (
    "You are a concise, accurate customer support assistant for Driftbox. "
    "Answer using only verified product knowledge and give actionable steps."
)

CHATML_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{question}<|im_end|>\n"
    "<|im_start|>assistant\n{answer}<|im_end|>\n"
)

LLAMA3_TEMPLATE = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n{answer}<|eot_id|>"
)


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — dedup key."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load_rows(path: Path) -> list[dict]:
    """Load raw rows from CSV, JSON (list) or JSONL into a uniform dict shape."""
    rows: list[dict] = []
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for raw in reader:
                rows.append(
                    {
                        "question": (raw.get("question") or "").strip(),
                        "answer": (raw.get("ideal_answer") or raw.get("answer") or "").strip(),
                        "product_area": (raw.get("product_area") or "").strip(),
                    }
                )
    elif suffix in (".json", ".jsonl"):
        with open(path, encoding="utf-8") as fh:
            if suffix == ".jsonl":
                records = [json.loads(line) for line in fh if line.strip()]
            else:
                data = json.load(fh)
                records = data if isinstance(data, list) else data.get("data", [])
        for rec in records:
            if "messages" in rec:
                question = next(
                    (m["content"] for m in rec["messages"] if m.get("role") == "user"), ""
                )
                answer = next(
                    (m["content"] for m in rec["messages"] if m.get("role") == "assistant"), ""
                )
            else:
                question = rec.get("question", "")
                answer = rec.get("ideal_answer") or rec.get("answer") or ""
            rows.append(
                {
                    "question": str(question).strip(),
                    "answer": str(answer).strip(),
                    "product_area": str(rec.get("product_area", "")).strip(),
                }
            )
    else:
        sys.exit(f"Unsupported input format: {path.suffix} (expected .csv, .json or .jsonl)")
    return [r for r in rows if r["question"] and r["answer"]]


def drop_exact_dups(rows: list[dict]) -> tuple[list[dict], int]:
    seen: set[str] = set()
    kept: list[dict] = []
    dropped = 0
    for row in rows:
        key = normalize(row["question"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, dropped


def drop_near_dups(rows: list[dict], threshold: float) -> tuple[list[dict], int]:
    """O(n^2) pairwise near-dup check — fine below ~20k rows. difflib's
    quick-ratio ladder skips most pairs before the expensive full ratio."""
    kept: list[dict] = []
    kept_norm: list[str] = []
    dropped = 0
    for row in rows:
        candidate = normalize(row["question"])
        is_dup = False
        for prev in kept_norm:
            matcher = difflib.SequenceMatcher(None, prev, candidate)
            if matcher.real_quick_ratio() < threshold:
                continue
            if matcher.quick_ratio() < threshold:
                continue
            if matcher.ratio() >= threshold:
                is_dup = True
                break
        if is_dup:
            dropped += 1
        else:
            kept.append(row)
            kept_norm.append(candidate)
    return kept, dropped


def filter_lengths(
    rows: list[dict], min_question: int, min_answer: int, max_total: int
) -> tuple[list[dict], int]:
    kept: list[dict] = []
    dropped = 0
    for row in rows:
        total = len(row["question"]) + len(row["answer"])
        if len(row["question"]) < min_question or len(row["answer"]) < min_answer:
            dropped += 1
        elif total > max_total:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def to_record(row: dict, system: str, template: str) -> dict:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["answer"]},
    ]
    record: dict = {"messages": messages}
    if row.get("product_area"):
        record["product_area"] = row["product_area"]
    if template == "chatml":
        record["text"] = CHATML_TEMPLATE.format(
            system=system, question=row["question"], answer=row["answer"]
        )
    elif template == "llama3":
        record["text"] = LLAMA3_TEMPLATE.format(
            system=system, question=row["question"], answer=row["answer"]
        )
    return record


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def percentile(sorted_values: list[int], pct: float) -> int:
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, int(round(pct * (len(sorted_values) - 1))))
    return sorted_values[idx]


def build_stats(rows: list[dict], counters: dict, n_train: int, n_val: int) -> dict:
    answer_lengths = sorted(len(r["answer"]) for r in rows)
    areas: dict[str, int] = {}
    for row in rows:
        area = row.get("product_area") or "(none)"
        areas[area] = areas.get(area, 0) + 1
    return {
        **counters,
        "kept": len(rows),
        "train": n_train,
        "val": n_val,
        "answer_chars_p50": percentile(answer_lengths, 0.50),
        "answer_chars_p90": percentile(answer_lengths, 0.90),
        "answer_chars_max": answer_lengths[-1] if answer_lengths else 0,
        "est_answer_tokens_p50": percentile(answer_lengths, 0.50) // 4,
        "product_area_distribution": dict(sorted(areas.items())),
    }


def print_stats(stats: dict) -> None:
    print("\n=== Dataset stats ===")
    print(f"  loaded rows:          {stats['loaded']}")
    print(f"  exact duplicates:     -{stats['exact_dups']}")
    print(f"  near duplicates:      -{stats['near_dups']}")
    print(f"  length-filtered:      -{stats['length_filtered']}")
    print(f"  kept:                 {stats['kept']}  (train {stats['train']} / val {stats['val']})")
    print(
        f"  answer length chars:  p50={stats['answer_chars_p50']}  "
        f"p90={stats['answer_chars_p90']}  max={stats['answer_chars_max']}"
    )
    print(f"  est. answer tokens:   ~{stats['est_answer_tokens_p50']} (p50, chars/4)")
    print("  product areas:")
    for area, count in stats["product_area_distribution"].items():
        print(f"    {area:<12} {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="Raw data file: .csv, .json or .jsonl")
    parser.add_argument("--outdir", default="data/processed", help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument(
        "--system", default=DEFAULT_SYSTEM, help="System prompt baked into every example"
    )
    parser.add_argument(
        "--template",
        choices=["none", "chatml", "llama3"],
        default="none",
        help="Also render a raw `text` field with this template (default: messages only)",
    )
    parser.add_argument("--min-question-chars", type=int, default=8)
    parser.add_argument("--min-answer-chars", type=int, default=20)
    parser.add_argument(
        "--max-total-chars",
        type=int,
        default=8000,
        help="Drop rows whose question+answer exceed this (~2000 tokens)",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.92,
        help="SequenceMatcher ratio above which two questions count as duplicates",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Input file not found: {input_path}")

    rows = load_rows(input_path)
    counters = {"loaded": len(rows)}

    rows, counters["exact_dups"] = drop_exact_dups(rows)
    rows, counters["near_dups"] = drop_near_dups(rows, args.near_dup_threshold)
    rows, counters["length_filtered"] = filter_lengths(
        rows, args.min_question_chars, args.min_answer_chars, args.max_total_chars
    )

    if not rows:
        sys.exit("No rows survived filtering — check the input columns and thresholds.")

    random.Random(args.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_ratio)) if len(rows) > 1 else 0
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    template = args.template if args.template != "none" else ""

    write_jsonl(outdir / "train.jsonl", [to_record(r, args.system, template) for r in train_rows])
    write_jsonl(outdir / "val.jsonl", [to_record(r, args.system, template) for r in val_rows])

    stats = build_stats(rows, counters, len(train_rows), len(val_rows))
    with open(outdir / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)

    print_stats(stats)
    print(f"\nWrote {outdir / 'train.jsonl'}, {outdir / 'val.jsonl'}, {outdir / 'stats.json'}")
    print("Next: grow the dataset for free with synthetic_data.py, then train with train_sft.py.")


if __name__ == "__main__":
    main()
