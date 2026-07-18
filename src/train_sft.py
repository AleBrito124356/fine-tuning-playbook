#!/usr/bin/env python
"""QLoRA supervised fine-tuning with transformers + peft + trl.

Loads the base model in 4-bit NF4 (bitsandbytes), attaches LoRA adapters and
trains on chat-format JSONL ({"messages": [...]}) produced by
prepare_dataset.py / synthetic_data.py. All hyperparameters live in YAML.

Usage:
    python src/train_sft.py --config configs/sft_llama31_8b.yaml
    python src/train_sft.py --config configs/sft_llama31_8b.yaml --resume
    python src/train_sft.py --config configs/sft_llama31_8b.yaml \
        --resume runs/sft-llama31-8b/checkpoint-100

Requires a CUDA GPU: ~10-12 GB VRAM for an 8B model at seq len 2048.
bitsandbytes needs Linux or WSL2 on Windows.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_model_and_tokenizer(cfg: dict):
    compute_dtype = torch.bfloat16 if cfg["training"].get("bf16", True) else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    hf_token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        token=hf_token,
    )
    model.config.use_cache = False  # incompatible with gradient checkpointing
    return model, tokenizer


def build_datasets(cfg: dict, tokenizer):
    data_files = {"train": cfg["train_file"]}
    if cfg.get("val_file") and Path(cfg["val_file"]).exists():
        data_files["validation"] = cfg["val_file"]
    raw = load_dataset("json", data_files=data_files)

    def to_text(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    def render(split):
        return split.map(to_text, remove_columns=list(split.column_names))

    train_ds = render(raw["train"])
    eval_ds = render(raw["validation"]) if "validation" in raw else None
    return train_ds, eval_ds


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

    model, tokenizer = build_model_and_tokenizer(cfg)
    train_ds, eval_ds = build_datasets(cfg, tokenizer)
    print(f"Train examples: {len(train_ds)} | val: {len(eval_ds) if eval_ds else 0}")

    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=list(lora["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    tr = cfg["training"]
    use_bf16 = bool(tr.get("bf16", True))
    sft_args = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=tr["num_train_epochs"],
        per_device_train_batch_size=tr["per_device_train_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=float(tr["learning_rate"]),
        lr_scheduler_type=tr.get("lr_scheduler_type", "cosine"),
        warmup_ratio=tr.get("warmup_ratio", 0.03),
        weight_decay=tr.get("weight_decay", 0.0),
        logging_steps=tr.get("logging_steps", 10),
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=tr.get("eval_steps", 50) if eval_ds is not None else None,
        save_strategy="steps",
        save_steps=tr.get("save_steps", 50),
        save_total_limit=tr.get("save_total_limit", 3),
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=tr.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=tr.get("optim", "paged_adamw_8bit"),
        max_seq_length=cfg.get("max_seq_length", 2048),
        packing=cfg.get("packing", True),
        dataset_text_field="text",
        seed=cfg.get("seed", 42),
        report_to=tr.get("report_to", "none"),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    resume = args.resume if isinstance(args.resume, str) else bool(args.resume)
    trainer.train(resume_from_checkpoint=resume or None)

    final_dir = Path(cfg["output_dir"]) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nDone. LoRA adapter saved to {final_dir}")
    print("Next: evaluate.py for a before/after report, or train_dpo.py for preference tuning.")


if __name__ == "__main__":
    main()
