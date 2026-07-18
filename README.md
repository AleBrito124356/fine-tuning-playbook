# fine-tuning-playbook

End-to-end LLM fine-tuning playbook: dataset prep, QLoRA SFT, DPO, evaluation, adapter merging and GGUF export — with VRAM tables for consumer GPUs.

![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-free%20tier-76B900)
![VRAM](https://img.shields.io/badge/QLoRA%208B-10--12%20GB%20VRAM-orange)

## Why

Most fine-tuning tutorials stop at `trainer.train()`. The expensive mistakes happen everywhere else: training on 30 hand-written rows, discovering the chat template was wrong after the GPU bill, shipping a model that "feels better" with no evidence, or getting stuck at the very end because nobody explained how the adapter becomes a GGUF you can actually serve.

This repo is the operational half. Two design decisions drive it:

1. **Everything before and after the GPU costs $0.** Dataset bootstrapping (paraphrases, DPO hard negatives, self-critique filtering) and LLM-as-judge evaluation run on NVIDIA NIM's free tier. You iterate on data and evals for free, and only rent GPU hours once the dataset is worth training on.
2. **Consumer hardware is the target.** Every config fits an RTX 3060 12 GB. No A100 assumptions, no DeepSpeed configs you'll never use.

## Should you even fine-tune?

```mermaid
flowchart TD
    A[Model output is wrong or off-brand] --> B{Does better prompting fix it?}
    B -- yes --> P["Prompt engineering<br/>(hours, $0)"]
    B -- no --> C{"Is the missing piece knowledge<br/>that changes over time?"}
    C -- yes --> R["RAG<br/>(days, cheap — see rag-blueprints)"]
    C -- no --> D{"Do you need new behavior:<br/>tone, format, domain procedure?"}
    D -- yes --> F["Fine-tuning<br/>(this playbook)"]
    D -- no --> P
```

Fine-tuning buys **behavior**: a voice, a format, a domain procedure the base model won't hold reliably through a prompt. It is the wrong tool for injecting fresh facts — that's RAG. The two combine well: RAG for knowledge, a fine-tune for how the model uses it.

## The pipeline

```mermaid
flowchart LR
    subgraph FREE["Free — NVIDIA NIM, no GPU"]
        A["1 · prepare_dataset.py<br/>clean, dedup, split"] --> B["2 · synthetic_data.py<br/>paraphrases + DPO pairs"]
    end
    subgraph GPU["Your GPU (12 GB is enough)"]
        C["3 · train_sft.py<br/>QLoRA SFT"] --> D["4 · train_dpo.py<br/>DPO"]
    end
    B --> C
    D --> E["5 · evaluate.py<br/>NIM judge — free"]
    E --> F["6 · merge_and_export.py<br/>safetensors → GGUF → Ollama"]
    E -. "win rate flat?<br/>fix data, retrain" .-> C
```

## VRAM budget

| Setup | Method | Training VRAM | Fits on |
|---|---|---|---|
| Llama 3.1 8B, seq 2048 | QLoRA 4-bit, r=16 | ~10–12 GB | RTX 3060 12GB / 4070 / 5070 |
| Qwen 2.5 7B, seq 2048 | QLoRA 4-bit, r=16 | ~9–11 GB | RTX 3060 12GB / 4070 / 5070 |
| 8B, seq 2048 | LoRA 16-bit | ~20+ GB | RTX 3090 / 4090 (24 GB) |
| 8B | Full fine-tune | ~60+ GB | Multi-GPU only |
| Result (Q4_K_M GGUF) | Inference | ~6 GB | Any 8 GB card, or CPU |

If you OOM: drop `max_seq_length` to 1024 (biggest lever), then `per_device_train_batch_size` to 1 with doubled `gradient_accumulation_steps`.

## Quickstart

```bash
git clone https://github.com/AleBrito124356/fine-tuning-playbook
cd fine-tuning-playbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Get the free NVIDIA API key (2 minutes): sign up at [build.nvidia.com](https://build.nvidia.com) (no credit card), open any model page, click **Get API Key**, and paste the `nvapi-...` key into `.env`. Free credits cover the entire synthetic-data + evaluation loop.

Notes:
- Steps 1, 2 and 5 (judging) run on any machine — no GPU.
- Steps 3 and 4 need a CUDA GPU; `bitsandbytes` requires Linux or WSL2 on Windows.
- `meta-llama` bases are gated on Hugging Face: accept the license and set `HF_TOKEN`. Use the Qwen config for zero friction.

## Walkthrough

### 1. Prepare the dataset

```bash
python src/prepare_dataset.py data/example_raw.csv --outdir data/processed
```

Cleans, dedups (exact + `difflib` near-dup), length-filters, splits, and writes `{"messages": [...]}` JSONL plus a stats report:

```
=== Dataset stats ===
  loaded rows:          30
  exact duplicates:     -0
  near duplicates:      -0
  length-filtered:      -0
  kept:                 30  (train 27 / val 3)
  answer length chars:  p50=249  p90=314  max=402
```

The shipped CSV is a 30-row customer-support seed set for a fictional product. Replace it with your own `question,ideal_answer,product_area` rows — 30 vetted seeds is a realistic starting point, which is exactly why step 2 exists.

### 2. Grow it for free (NVIDIA NIM)

```bash
# 3 paraphrases per seed -> ~90 extra SFT rows
python src/synthetic_data.py data/example_raw.csv --mode paraphrase --n 3 \
    --out data/synthetic_sft.jsonl

# plausible-but-flawed answers -> DPO preference pairs
python src/synthetic_data.py data/example_raw.csv --mode dpo \
    --out data/dpo_pairs.jsonl
```

Every generation passes a self-critique gate (the model scores its own output 1–10; below `--min-score 7` is dropped). Expect to discard 10–30% — that filter is the difference between synthetic data and noise. Re-run `prepare_dataset.py` over the combined seed + synthetic rows before training.

### 3. QLoRA SFT

```bash
python src/train_sft.py --config configs/sft_llama31_8b.yaml
# crashed at step 120? pick up where you left off:
python src/train_sft.py --config configs/sft_llama31_8b.yaml --resume
```

4-bit NF4 base, LoRA r=16 on all linear projections, packing, cosine schedule, paged 8-bit AdamW. On a 12 GB card an 8B model trains at roughly 2–4 s/step with the default effective batch of 16. The adapter lands in `runs/sft-llama31-8b/final` (~200 MB — the base model is never modified).

### 4. DPO (optional but worth it)

```bash
python src/train_dpo.py --config configs/dpo.yaml
```

Preference-tunes the SFT adapter on `prompt/chosen/rejected` pairs. The reference model is the adapter-disabled base — no second model in VRAM. One epoch, learning rate 40x lower than SFT. Watch `rewards/margins` in the logs: it should climb steadily.

### 5. Evaluate — prove it worked

```bash
python src/evaluate.py --adapter runs/dpo-llama31-8b/final          # on the GPU box
python src/evaluate.py --skip-generation                            # re-judge anywhere, $0
```

Runs the fixed eval set through base and tuned model, computes exact-match + ROUGE-L on extractive items, then a pairwise NIM judge with randomized A/B order (position bias is real). Output:

```
Fine-tuned won 9, base won 2, ties 1 — win rate 82%
Report written to results/eval_report.md
```

If the win rate is not clearly above 50%, do not ship. Go back to step 2 — the fix is almost always data, not hyperparameters.

### 6. Merge and export to GGUF / Ollama

```bash
python src/merge_and_export.py --adapter runs/dpo-llama31-8b/final --name support-8b
```

Merges the adapter into fp16 weights (CPU, ~20 GB RAM, no GPU needed), saves safetensors, writes an Ollama `Modelfile`, and prints the exact `llama.cpp` convert + quantize commands for `Q4_K_M` and `Q5_K_M`. End state:

```bash
ollama run support-8b "How do I turn on two-factor authentication?"
```

## Failure modes and how to catch them

| Failure | Symptom | Fix |
|---|---|---|
| **Overfitting** | Eval loss turns upward while train loss keeps falling; model parrots training answers verbatim | Fewer epochs, more (synthetic) data, higher LoRA dropout, lower r |
| **Catastrophic forgetting** | Domain answers great, but the model fails trivial general questions; judge win rate high on-domain and terrible off-domain | Lower LR, 1–2 epochs max, mix 10–20% general chat data into training |
| **Chat-template mismatch** | Output contains literal `<|im_start|>` / `<|eot_id|>` tokens, or the model never stops generating | Train and infer with the same template — this repo always applies the tokenizer's own `apply_chat_template`; never hand-format for one side only |
| **Train loss ≈ 0 immediately** | Loss collapses in the first steps | Eval set leaked into training or heavy duplication — check the dedup counts in `stats.json` |
| **DPO margins flat** | `rewards/margins` hovers near 0 for the whole run | Rejected answers too easy (obviously bad) or too hard (as good as chosen) — regenerate with `synthetic_data.py`, check its critique scores |

The loss curve tells you overfitting; only the eval harness tells you forgetting. Run step 5 after every training change — it's free.

## Project structure

```
fine-tuning-playbook/
├── configs/
│   ├── sft_llama31_8b.yaml     # QLoRA SFT — Llama 3.1 8B (commented hyperparams)
│   ├── sft_qwen25_7b.yaml      # QLoRA SFT — Qwen 2.5 7B (no HF gating)
│   └── dpo.yaml                # DPO on top of the SFT adapter
├── data/
│   ├── example_raw.csv         # 30-row customer-support seed dataset
│   └── eval_set.jsonl          # fixed before/after eval set
├── src/
│   ├── nim_client.py           # shared NVIDIA NIM client (retry, .env, key guidance)
│   ├── prepare_dataset.py      # CSV/JSON -> chat JSONL: dedup, filter, split, stats
│   ├── synthetic_data.py       # NIM-powered paraphrases + DPO negatives + self-critique
│   ├── train_sft.py            # QLoRA SFT (transformers + peft + trl)
│   ├── train_dpo.py            # DPO with adapter-as-reference
│   ├── evaluate.py             # base-vs-tuned: EM, ROUGE-L, NIM judge, markdown report
│   └── merge_and_export.py     # merge LoRA -> safetensors -> GGUF/Ollama commands
├── .env.example
├── requirements.txt
└── README.md
```

## Related projects

More free-NIM repos from the same author:

- [llm-eval-toolkit](https://github.com/AleBrito124356/llm-eval-toolkit) — prompt regression testing and LLM evaluation harness: YAML suites, judge rubrics, pairwise A/B, CI-ready. The natural next step after step 5 here.
- [rag-blueprints](https://github.com/AleBrito124356/rag-blueprints) — 8 RAG architectures from naive to agentic. The other branch of the decision tree above.
- [nim-agent-lab](https://github.com/AleBrito124356/nim-agent-lab) — 12 production-grade AI agent patterns in pure Python on free NVIDIA NIM APIs.
- [nim-free-api-quickstarts](https://github.com/AleBrito124356/nim-free-api-quickstarts) — minimal copy-paste quickstarts for every free NIM capability.

## License

[MIT](LICENSE) — Copyright (c) 2026 Alejandro Brito
