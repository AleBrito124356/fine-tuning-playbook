#!/usr/bin/env python
"""Before/after evaluation: base model vs fine-tuned adapter.

Steps:
    1. Generate answers for a fixed eval set with the base model and with
       base + LoRA adapter (greedy decoding, identical prompts).
    2. Score extractive items with relaxed exact-match and ROUGE-L
       (LCS-based, no extra dependencies).
    3. Run a pairwise LLM-as-judge over every item on free NVIDIA NIM,
       with randomized A/B order to cancel position bias.
    4. Write a markdown report with win rates and per-item details.

Generation needs the training GPU. Judging only needs NVIDIA_API_KEY — the
generations are cached in results/generations.json, so you can copy that file
to any machine and re-judge with --skip-generation for $0.

Usage:
    python src/evaluate.py --base-model meta-llama/Llama-3.1-8B-Instruct \
        --adapter runs/sft-llama31-8b/final
    python src/evaluate.py --skip-generation            # re-judge cached answers
    python src/evaluate.py --adapter runs/... --skip-judge   # metrics only, no API
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import sys
from pathlib import Path

DEFAULT_SYSTEM = (
    "You are a concise, accurate customer support assistant for Driftbox. "
    "Answer using only verified product knowledge and give actionable steps."
)

JUDGE_SYSTEM = (
    "You are an impartial evaluator of customer-support answers. Judge only "
    "quality: factual consistency with the reference, completeness, "
    "actionability, and concision. Ignore style flourishes. Longer is not better."
)

JUDGE_TEMPLATE = """\
Question:
{question}

Reference answer (ground truth):
{reference}

Answer A:
{answer_a}

Answer B:
{answer_b}

Which answer is better? Reply with JSON only:
{{"winner": "A" | "B" | "tie", "reason": "<one sentence>"}}"""


# ---------------------------------------------------------------- text metrics


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def relaxed_exact_match(prediction: str, reference: str) -> bool:
    """True if the normalized reference equals or is contained in the prediction."""
    pred, ref = normalize(prediction), normalize(reference)
    return bool(ref) and (ref == pred or ref in pred)


def lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length, O(len(a)*len(b)) with two rows."""
    prev = [0] * (len(b) + 1)
    for token in a:
        curr = [0]
        for j, other in enumerate(b, start=1):
            if token == other:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[j - 1]))
        prev = curr
    return prev[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize(prediction).split()
    ref_tokens = normalize(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


# ----------------------------------------------------------------- generation


def load_eval_set(path: Path) -> list[dict]:
    items: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            items.append(
                {
                    "question": rec["question"],
                    "reference": rec["reference"],
                    "type": rec.get("type", "open"),
                }
            )
    return items


def generate_all(args, questions: list[str]) -> tuple[list[str], list[str]]:
    """Load the base model once, generate base answers, attach the adapter,
    generate tuned answers. Heavy imports are local so judge-only runs never
    touch torch."""
    import os

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hf_token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)

    load_kwargs: dict = {"device_map": "auto", "token": hf_token}
    if args.full_precision:
        load_kwargs["torch_dtype"] = torch.float16
    else:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    model.eval()

    def run(current_model, tag: str) -> list[str]:
        answers: list[str] = []
        for i, question in enumerate(questions, 1):
            messages = [
                {"role": "system", "content": args.system},
                {"role": "user", "content": question},
            ]
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(current_model.device)
            with torch.no_grad():
                output = current_model.generate(
                    inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            answer = tokenizer.decode(
                output[0][inputs.shape[1] :], skip_special_tokens=True
            ).strip()
            answers.append(answer)
            print(f"  [{tag}] {i}/{len(questions)}")
        return answers

    print("Generating with base model...")
    base_answers = run(model, "base")

    from peft import PeftModel

    print(f"Attaching adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    tuned_answers = run(model, "tuned")
    return base_answers, tuned_answers


# -------------------------------------------------------------------- judging


def parse_winner(raw: str) -> str:
    """Extract A / B / tie from the judge reply; unparseable counts as tie."""
    match = re.search(r'"winner"\s*:\s*"(A|B|tie)"', raw, re.IGNORECASE)
    if match:
        value = match.group(1)
        return "tie" if value.lower() == "tie" else value.upper()
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            value = str(parsed.get("winner", "")).strip()
            if value.upper() in ("A", "B"):
                return value.upper()
            if value.lower() == "tie":
                return "tie"
        except json.JSONDecodeError:
            pass
    lowered = raw.strip().lower()
    if lowered.startswith("a") and not lowered.startswith("answer b"):
        return "A"
    if lowered.startswith("b"):
        return "B"
    return "tie"


def judge_all(items: list[dict], judge_model: str | None, seed: int) -> dict:
    from nim_client import chat, get_client, get_model

    client = get_client()
    model = judge_model or get_model()
    rng = random.Random(seed)
    wins = {"base": 0, "tuned": 0, "tie": 0}
    print(f"\nJudging {len(items)} items with {model} (randomized A/B order)...")
    for i, item in enumerate(items, 1):
        flip = rng.random() < 0.5  # flip=True -> A is tuned
        answer_a = item["tuned_answer"] if flip else item["base_answer"]
        answer_b = item["base_answer"] if flip else item["tuned_answer"]
        prompt = JUDGE_TEMPLATE.format(
            question=item["question"],
            reference=item["reference"],
            answer_a=answer_a,
            answer_b=answer_b,
        )
        raw = chat(
            client,
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            model=model,
            temperature=0.0,
            max_tokens=200,
        )
        letter = parse_winner(raw)
        if letter == "tie":
            winner = "tie"
        elif letter == "A":
            winner = "tuned" if flip else "base"
        else:
            winner = "base" if flip else "tuned"
        item["judge_winner"] = winner
        wins[winner] += 1
        print(f"  [{i}/{len(items)}] winner: {winner}")
    return wins


# --------------------------------------------------------------------- report


def truncate(text: str, limit: int = 300) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def write_report(path: Path, meta: dict, items: list[dict], wins: dict | None) -> None:
    lines: list[str] = []
    lines.append("# Evaluation report: base vs fine-tuned")
    lines.append("")
    lines.append(f"- Date: {datetime.date.today().isoformat()}")
    lines.append(f"- Base model: `{meta['base_model']}`")
    lines.append(f"- Adapter: `{meta['adapter']}`")
    lines.append(f"- Eval items: {len(items)}")
    lines.append("")

    if wins is not None:
        judged = wins["base"] + wins["tuned"] + wins["tie"]
        decisive = wins["base"] + wins["tuned"]
        win_rate = (wins["tuned"] / decisive * 100) if decisive else 0.0
        lines.append("## LLM-as-judge (pairwise, randomized order)")
        lines.append("")
        lines.append("| Outcome | Count |")
        lines.append("|---|---|")
        lines.append(f"| Fine-tuned wins | {wins['tuned']} |")
        lines.append(f"| Base wins | {wins['base']} |")
        lines.append(f"| Ties | {wins['tie']} |")
        lines.append("")
        lines.append(
            f"**Fine-tuned win rate: {win_rate:.0f}%** of decisive comparisons "
            f"({decisive}/{judged} decisive)."
        )
        lines.append("")

    extractive = [it for it in items if it["type"] == "extractive"]
    if extractive:
        base_em = mean([float(relaxed_exact_match(it["base_answer"], it["reference"])) for it in extractive])
        tuned_em = mean([float(relaxed_exact_match(it["tuned_answer"], it["reference"])) for it in extractive])
        base_rouge = mean([rouge_l_f1(it["base_answer"], it["reference"]) for it in extractive])
        tuned_rouge = mean([rouge_l_f1(it["tuned_answer"], it["reference"]) for it in extractive])
        lines.append(f"## Extractive metrics ({len(extractive)} items)")
        lines.append("")
        lines.append("| Metric | Base | Fine-tuned |")
        lines.append("|---|---|---|")
        lines.append(f"| Relaxed exact match | {base_em:.2f} | {tuned_em:.2f} |")
        lines.append(f"| ROUGE-L F1 | {base_rouge:.3f} | {tuned_rouge:.3f} |")
        lines.append("")

    lines.append("## Per-item results")
    lines.append("")
    for i, item in enumerate(items, 1):
        lines.append(f"### {i}. {item['question']}")
        lines.append("")
        lines.append(f"- Type: `{item['type']}`")
        if "judge_winner" in item:
            lines.append(f"- Judge winner: **{item['judge_winner']}**")
        if item["type"] == "extractive":
            lines.append(
                f"- ROUGE-L: base {rouge_l_f1(item['base_answer'], item['reference']):.3f} "
                f"/ tuned {rouge_l_f1(item['tuned_answer'], item['reference']):.3f}"
            )
        lines.append(f"- Reference: {truncate(item['reference'])}")
        lines.append(f"- Base: {truncate(item['base_answer'])}")
        lines.append(f"- Tuned: {truncate(item['tuned_answer'])}")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eval-set", default="data/eval_set.jsonl")
    parser.add_argument("--base-model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter", default="runs/sft-llama31-8b/final")
    parser.add_argument("--out", default="results/eval_report.md")
    parser.add_argument(
        "--generations",
        default="results/generations.json",
        help="Cache file for model outputs (reused with --skip-generation)",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Reuse cached generations — no GPU needed",
    )
    parser.add_argument(
        "--skip-judge", action="store_true", help="Metrics only — no NIM API calls"
    )
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--judge-model", default=None, help="Override NIM_MODEL for judging")
    parser.add_argument(
        "--full-precision", action="store_true", help="Load base in fp16 instead of 4-bit"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from nim_client import load_dotenv_if_present

    load_dotenv_if_present()

    gen_path = Path(args.generations)
    if args.skip_generation:
        if not gen_path.exists():
            sys.exit(f"No cached generations at {gen_path} — run once without --skip-generation.")
        cached = json.loads(gen_path.read_text(encoding="utf-8"))
        meta = {"base_model": cached["base_model"], "adapter": cached["adapter"]}
        items = cached["items"]
        print(f"Loaded {len(items)} cached generations from {gen_path}")
    else:
        eval_items = load_eval_set(Path(args.eval_set))
        questions = [item["question"] for item in eval_items]
        base_answers, tuned_answers = generate_all(args, questions)
        items = []
        for item, base_ans, tuned_ans in zip(eval_items, base_answers, tuned_answers):
            items.append({**item, "base_answer": base_ans, "tuned_answer": tuned_ans})
        meta = {"base_model": args.base_model, "adapter": args.adapter}
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        gen_path.write_text(
            json.dumps({**meta, "items": items}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Cached generations to {gen_path}")

    wins = None
    if not args.skip_judge:
        wins = judge_all(items, args.judge_model, args.seed)

    report_path = Path(args.out)
    write_report(report_path, meta, items, wins)
    print(f"\nReport written to {report_path}")
    if wins is not None:
        decisive = wins["base"] + wins["tuned"]
        rate = (wins["tuned"] / decisive * 100) if decisive else 0.0
        print(
            f"Fine-tuned won {wins['tuned']}, base won {wins['base']}, "
            f"ties {wins['tie']} — win rate {rate:.0f}%"
        )


if __name__ == "__main__":
    main()
