#!/usr/bin/env python
"""Grow a fine-tuning dataset from seed examples using free NVIDIA NIM models.

Two modes:
    paraphrase  Generate N paraphrases of each seed question and pair them
                with the original vetted answer — more SFT rows for $0.
    dpo         Generate a plausible-but-flawed answer per seed question as
                the "rejected" side of a DPO preference pair (the seed answer
                is "chosen").

Every generated row passes a self-critique gate: the model scores the
candidate 1-10 against the seed and anything below --min-score is dropped.
This filter is what separates usable synthetic data from noise — expect to
discard 10-30% of raw generations.

Usage:
    python src/synthetic_data.py data/example_raw.csv --mode paraphrase --n 3 \
        --out data/synthetic_sft.jsonl
    python src/synthetic_data.py data/example_raw.csv --mode dpo \
        --out data/dpo_pairs.jsonl

Requires NVIDIA_API_KEY in .env (free at https://build.nvidia.com). No GPU needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from nim_client import chat, get_client, get_model
from prepare_dataset import DEFAULT_SYSTEM, normalize

PARAPHRASE_PROMPT = """\
You write training data for a customer-support assistant. Rewrite the question
below in {n} different ways a real customer might phrase it. Vary tone, length
and formality (terse, frustrated, polite, typo-prone), but keep the meaning
identical — same problem, same intent.

Return ONLY a JSON array of {n} strings, nothing else.

Question: {question}"""

HARD_NEGATIVE_PROMPT = """\
You are creating "rejected" answers for preference training (DPO). Given a
support question and its reference answer, write one answer that LOOKS helpful
but is meaningfully worse: subtly wrong on a detail, vague where the reference
is specific, missing a key step, or confidently answering a slightly different
question. Do NOT make it comically bad — it must be a plausible answer a
mediocre assistant would give. Match the reference's approximate length.

Return ONLY the rejected answer text.

Question: {question}

Reference (good) answer: {reference}"""

PARAPHRASE_CRITIQUE = """\
Rate 1-10 whether the paraphrase asks exactly the same thing as the original
question. 10 = identical intent, natural customer phrasing. 5 = related but
shifts the scope. 1 = different meaning or nonsense.

Original: {original}
Paraphrase: {candidate}

Reply with only the integer."""

NEGATIVE_CRITIQUE = """\
Rate 1-10 how useful this candidate is as a "rejected" answer for preference
training. 10 = fluent and plausible but clearly worse than the reference
(subtly wrong, vague, or incomplete). 5 = somewhat worse but the gap is
ambiguous. 1 = either just as good as the reference, or obviously broken text.

Question: {question}
Reference answer: {reference}
Candidate rejected answer: {candidate}

Reply with only the integer."""


def load_seeds(path: Path) -> list[dict]:
    """Load seed pairs from CSV, JSON list, or JSONL (raw or messages format)."""
    rows: list[dict] = []
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as fh:
            for raw in csv.DictReader(fh):
                question = (raw.get("question") or "").strip()
                answer = (raw.get("ideal_answer") or raw.get("answer") or "").strip()
                if question and answer:
                    rows.append(
                        {
                            "question": question,
                            "answer": answer,
                            "product_area": (raw.get("product_area") or "").strip(),
                        }
                    )
    else:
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
            if question and answer:
                rows.append(
                    {
                        "question": str(question).strip(),
                        "answer": str(answer).strip(),
                        "product_area": str(rec.get("product_area", "")).strip(),
                    }
                )
    return rows


def parse_json_array(raw: str) -> list[str]:
    """Extract a JSON array of strings; fall back to line-splitting."""
    start, end = raw.find("["), raw.rfind("]")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    lines: list[str] = []
    for line in raw.splitlines():
        cleaned = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().strip('"').strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def critique_score(client, prompt: str, judge_model: str) -> int | None:
    """Ask the model for a 1-10 score; None if unparseable (row is dropped)."""
    raw = chat(
        client,
        [{"role": "user", "content": prompt}],
        model=judge_model,
        temperature=0.0,
        max_tokens=8,
    )
    match = re.search(r"\d+", raw)
    if not match:
        return None
    return max(1, min(10, int(match.group())))


def run_paraphrase(client, seeds: list[dict], args, model: str) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    counters = {"generated": 0, "dropped_dup": 0, "dropped_critique": 0}
    for i, seed in enumerate(seeds, 1):
        raw = chat(
            client,
            [{"role": "user", "content": PARAPHRASE_PROMPT.format(n=args.n, question=seed["question"])}],
            model=model,
            temperature=args.temperature,
            max_tokens=800,
        )
        candidates = parse_json_array(raw)[: args.n]
        for candidate in candidates:
            counters["generated"] += 1
            if normalize(candidate) == normalize(seed["question"]):
                counters["dropped_dup"] += 1
                continue
            score = critique_score(
                client,
                PARAPHRASE_CRITIQUE.format(original=seed["question"], candidate=candidate),
                model,
            )
            if score is None or score < args.min_score:
                counters["dropped_critique"] += 1
                continue
            record = {
                "messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM},
                    {"role": "user", "content": candidate},
                    {"role": "assistant", "content": seed["answer"]},
                ],
                "source": "paraphrase",
                "critique_score": score,
            }
            if seed.get("product_area"):
                record["product_area"] = seed["product_area"]
            kept.append(record)
        print(f"  [{i}/{len(seeds)}] {seed['question'][:60]}... -> +{len(candidates)} candidates")
    return kept, counters


def run_dpo(client, seeds: list[dict], args, model: str) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    counters = {"generated": 0, "dropped_dup": 0, "dropped_critique": 0}
    for i, seed in enumerate(seeds, 1):
        for _ in range(args.n):
            rejected = chat(
                client,
                [
                    {
                        "role": "user",
                        "content": HARD_NEGATIVE_PROMPT.format(
                            question=seed["question"], reference=seed["answer"]
                        ),
                    }
                ],
                model=model,
                temperature=args.temperature,
                max_tokens=600,
            )
            counters["generated"] += 1
            if normalize(rejected) == normalize(seed["answer"]):
                counters["dropped_dup"] += 1
                continue
            score = critique_score(
                client,
                NEGATIVE_CRITIQUE.format(
                    question=seed["question"], reference=seed["answer"], candidate=rejected
                ),
                model,
            )
            if score is None or score < args.min_score:
                counters["dropped_critique"] += 1
                continue
            record = {
                "prompt": seed["question"],
                "chosen": seed["answer"],
                "rejected": rejected,
                "critique_score": score,
            }
            if seed.get("product_area"):
                record["product_area"] = seed["product_area"]
            kept.append(record)
        print(f"  [{i}/{len(seeds)}] {seed['question'][:60]}...")
    return kept, counters


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="Seed data: .csv, .json or .jsonl")
    parser.add_argument("--mode", choices=["paraphrase", "dpo"], required=True)
    parser.add_argument("--out", required=True, help="Output JSONL path")
    parser.add_argument(
        "--n", type=int, default=3, help="Generations per seed (paraphrases or negatives)"
    )
    parser.add_argument(
        "--min-score", type=int, default=7, help="Self-critique threshold (1-10); below = dropped"
    )
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument(
        "--max-seeds", type=int, default=0, help="Cap the number of seeds (0 = all)"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Input file not found: {input_path}")

    seeds = load_seeds(input_path)
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]
    if not seeds:
        sys.exit("No usable seed rows found (need question + ideal_answer columns).")

    client = get_client()
    model = get_model()
    print(f"Model: {model} | mode: {args.mode} | seeds: {len(seeds)} | n per seed: {args.n}\n")

    if args.mode == "paraphrase":
        kept, counters = run_paraphrase(client, seeds, args, model)
    else:
        kept, counters = run_dpo(client, seeds, args, model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for record in kept:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n=== Synthetic data stats ===")
    print(f"  seeds:              {len(seeds)}")
    print(f"  raw generations:    {counters['generated']}")
    print(f"  dropped (dup):      {counters['dropped_dup']}")
    print(f"  dropped (critique): {counters['dropped_critique']}")
    print(f"  kept:               {len(kept)}")
    print(f"\nWrote {out_path}")
    if args.mode == "paraphrase":
        print(
            "Next: re-run prepare_dataset.py on the combined data, or append this file "
            "to data/processed/train.jsonl."
        )
    else:
        print("Next: train_sft.py first, then train_dpo.py with configs/dpo.yaml.")


if __name__ == "__main__":
    main()
