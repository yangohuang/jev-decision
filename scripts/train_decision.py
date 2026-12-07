#!/usr/bin/env python
"""Fine-tune a typed decision model (Jev / Laya / Clef style) with Unsloth.

The model reads a piece of state once, then scores every option of every
question and returns a calibrated probability distribution. It does not
generate text.

Recipe follows the official guide:
https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth

Differences from the guide's snippet:
  * the dataset is read from local parquet files instead of ``load_dataset``
    from the Hub, so the run works without network access to Hugging Face;
  * per-device batch size and gradient accumulation are configurable so the
    effective batch size (32) can be kept while fitting smaller GPUs;
  * ``--max-steps`` allows a short smoke run before committing to full epochs.

Usage:
    python scripts/train_decision.py --model Qwen3.5-0.8B --max-steps 60
    python scripts/train_decision.py --model Qwen3.5-4B --epochs 4

Environment:
    JEV_DATA_DIR       Directory holding train/test parquet files
    MODELSCOPE_CACHE   ModelScope cache root (default: ~/.cache/modelscope)
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("JEV_DATA_DIR", ROOT / "data" / "typed-decisions" / "all"))
MS_CACHE = Path(os.environ.get("MODELSCOPE_CACHE", Path.home() / ".cache" / "modelscope"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen3.5-0.8B",
                   choices=["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B"])
    p.add_argument("--epochs", type=float, default=2.0, help="ignored when --max-steps is set")
    p.add_argument("--max-steps", type=int, default=-1, help="-1 trains for the full --epochs")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4, help="LoRA learning rate")
    p.add_argument("--head-lr", type=float, default=1e-4, help="decision head learning rate")
    p.add_argument("--bs", type=int, default=4, help="per-device train batch size")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--output", default=None, help="run name under outputs/ (default: <model>-jev)")
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()


def find_snapshot(model_name):
    """Locate a locally cached ModelScope snapshot for ``unsloth/<model_name>``.

    Both cache layouts are supported: ``models/<org>--<name>/snapshots/<rev>``
    and ``hub/models/<org>/<name>/snapshots/<rev>``.
    """
    patterns = [
        MS_CACHE / "models" / f"unsloth--{model_name}" / "snapshots" / "*",
        MS_CACHE / "hub" / "models" / f"unsloth/{model_name}" / "snapshots" / "*",
    ]
    for pattern in patterns:
        for snapshot in sorted(glob.glob(str(pattern))):
            if os.path.exists(os.path.join(snapshot, "config.json")):
                return snapshot
    return ""


def main():
    args = parse_args()
    run_name = args.output or f"{args.model}-jev"
    out_dir = ROOT / "outputs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = find_snapshot(args.model)
    if not model_path:
        sys.exit(f"base model not found for unsloth/{args.model} under {MS_CACHE}.\n"
                 f"run: python scripts/download.py {args.model}")

    train_parquet = DATA_DIR / "train-00000-of-00001.parquet"
    test_parquet = DATA_DIR / "test-00000-of-00001.parquet"
    for path in (train_parquet, test_parquet):
        if not path.exists():
            sys.exit(f"dataset file missing: {path}")

    print(f"[info] base model : {model_path}")
    print(f"[info] data dir   : {DATA_DIR}")

    from datasets import load_dataset
    ds = load_dataset("parquet", data_files={"train": str(train_parquet), "test": str(test_parquet)})
    for split in ("train", "test"):
        n_decisions = sum(int(x) for x in ds[split]["n_questions"])
        print(f"[info] {split}: {len(ds[split])} rows, {n_decisions} decisions")

    import torch
    from unsloth import FastDecisionModel, DecisionTrainer, is_bfloat16_supported
    from transformers import TrainingArguments

    free_b, total_b = torch.cuda.mem_get_info()
    print(f"[info] GPU free/total = {free_b / 2**30:.2f} / {total_b / 2**30:.2f} GiB")

    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=model_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        local_files_only=True,
    )
    model = FastDecisionModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    items, report = FastDecisionModel.build_dataset(ds["train"], tokenizer, model)
    print(f"[info] built {len(items)} items; skipped {report['skipped']} of {report['total']} decisions")
    train_items, eval_items = FastDecisionModel.split_holdout(items, seed=args.seed)
    print(f"[info] split: train={len(train_items)} eval={len(eval_items)}")

    training_args = dict(
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        logging_steps=10,
        output_dir=str(out_dir),
        report_to="none",
        seed=args.seed,
        save_strategy="no",
    )
    if args.max_steps > 0:
        training_args.update(max_steps=args.max_steps, num_train_epochs=1, eval_strategy="no")
    else:
        training_args.update(num_train_epochs=int(args.epochs), eval_strategy="epoch")

    trainer = DecisionTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_items,
        eval_dataset=eval_items,
        args=TrainingArguments(**training_args),
        # head_learning_rate belongs to DecisionTrainer, not TrainingArguments
        head_learning_rate=args.head_lr,
    )

    started = time.time()
    trainer.train()
    train_secs = time.time() - started
    print(f"[info] training wall time: {train_secs / 60:.1f} min")

    metrics = FastDecisionModel.calibrate(model, tokenizer, eval_items)
    print(f"[info] holdout metrics: {json.dumps(metrics, default=str)}")
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    print(f"[info] peak VRAM: {peak_gb:.2f} GiB")

    lora_dir = out_dir / "lora"
    model.save_pretrained(str(lora_dir))
    print(f"[info] LoRA + head saved -> {lora_dir}")

    summary = {
        "run": run_name,
        "model": args.model,
        "epochs": args.epochs if args.max_steps < 0 else None,
        "max_steps": args.max_steps if args.max_steps > 0 else None,
        "lora_r": args.lora_r,
        "lr": args.lr,
        "head_lr": args.head_lr,
        "bs": args.bs,
        "grad_accum": args.grad_accum,
        "effective_batch": args.bs * args.grad_accum,
        "max_seq_length": args.max_seq_length,
        "train_items": len(train_items),
        "eval_items": len(eval_items),
        "holdout": metrics,
        "peak_vram_gib": round(peak_gb, 2),
        "train_minutes": round(train_secs / 60, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[info] summary -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
