#!/usr/bin/env python
"""Direct Preference Optimization on top of a QLoRA SFT adapter.

Loads the 4-bit base model, attaches the SFT LoRA adapter as trainable, and
runs trl's DPOTrainer on prompt/chosen/rejected JSONL (produced by
synthetic_data.py --mode dpo, or your own preference data). With a PEFT model
and ref_model=None, trl computes reference logits by disabling the adapter —
no second model in memory.

Usage:
    python src/train_dpo.py --config configs/dpo.yaml
    python src/train_dpo.py --config configs/dpo.yaml --resume

Requires a CUDA GPU. DPO holds chosen + rejected sequences per step, so it is
heavier per example than SFT — the config compensates with batch size 1.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import DPOConfig, DPOTrainer


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=None,
        help="Resume from latest checkpoint, or from an explicit checkpoint path",
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    tr = cfg["training"]

    adapter_path = Path(cfg["sft_adapter"])
    if not adapter_path.exists():
        raise SystemExit(
            f"SFT adapter not found at {adapter_path}. Run train_sft.py first — "
            "DPO from the raw base model on a small preference set degrades quality."
        )

    compute_dtype = torch.bfloat16 if tr.get("bf16", True) else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    hf_token = os.environ.get("HF_TOKEN") or None

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        token=hf_token,
    )
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)

    raw = load_dataset("json", data_files={"train": cfg["train_file"]})["train"]

    def format_row(example):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return {
            "prompt": prompt,
            "chosen": example["chosen"] + tokenizer.eos_token,
            "rejected": example["rejected"] + tokenizer.eos_token,
        }

    keep = ("prompt", "chosen", "rejected")
    dataset = raw.map(
        format_row, remove_columns=[c for c in raw.column_names if c not in keep]
    )
    print(f"Preference pairs: {len(dataset)}")

    use_bf16 = bool(tr.get("bf16", True))
    dpo_args = DPOConfig(
        output_dir=cfg["output_dir"],
        beta=cfg.get("beta", 0.1),
        max_length=cfg.get("max_length", 2048),
        max_prompt_length=cfg.get("max_prompt_length", 1024),
        num_train_epochs=tr["num_train_epochs"],
        per_device_train_batch_size=tr["per_device_train_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=float(tr["learning_rate"]),
        lr_scheduler_type=tr.get("lr_scheduler_type", "cosine"),
        warmup_ratio=tr.get("warmup_ratio", 0.1),
        logging_steps=tr.get("logging_steps", 10),
        save_strategy="steps",
        save_steps=tr.get("save_steps", 100),
        save_total_limit=tr.get("save_total_limit", 2),
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=tr.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=tr.get("optim", "paged_adamw_8bit"),
        seed=cfg.get("seed", 42),
        report_to=tr.get("report_to", "none"),
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT model: reference = adapter disabled, no extra VRAM
        args=dpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    resume = args.resume if isinstance(args.resume, str) else bool(args.resume)
    trainer.train(resume_from_checkpoint=resume or None)

    final_dir = Path(cfg["output_dir"]) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nDone. DPO adapter saved to {final_dir}")
    print(
        "Watch rewards/margins in the logs: a healthy run climbs steadily; a flat "
        "margin means the rejected answers were too easy or too hard."
    )
    print("Next: evaluate.py --adapter " + str(final_dir))


if __name__ == "__main__":
    main()
