#!/usr/bin/env python
"""Evaluate a trained decision model on the typed-decisions test split.

Reports accuracy, expected calibration error (ECE) and record accuracy, then
runs the example prediction from the official guide.

Usage:
    python scripts/eval_decision.py --model Qwen3.5-4B --run Qwen3.5-4B-jev-ep4
    python scripts/eval_decision.py --model Qwen3.5-4B --baseline   # untrained reference

Environment:
    JEV_DATA_DIR       Directory holding the test parquet file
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
    p.add_argument("--run", default=None, help="outputs/<run>/lora to load; omit with --baseline")
    p.add_argument("--baseline", action="store_true", help="evaluate the untrained base model")
    return p.parse_args()


def find_snapshot(model_name):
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
    model_path = find_snapshot(args.model)
    if not model_path:
        sys.exit(f"base model not found: unsloth/{args.model}")

    test_parquet = DATA_DIR / "test-00000-of-00001.parquet"
    if not test_parquet.exists():
        sys.exit(f"dataset file missing: {test_parquet}")

    from datasets import load_dataset
    from unsloth import FastDecisionModel

    ds = load_dataset("parquet", data_files={"test": str(test_parquet)})
    print(f"[info] test rows: {len(ds['test'])}")

    if args.baseline:
        # A freshly initialised head on the frozen base model: the reference
        # point for measuring what fine-tuning actually buys.
        model, tokenizer = FastDecisionModel.from_pretrained(
            model_name=model_path, max_seq_length=2048, load_in_4bit=True, local_files_only=True)
        model = FastDecisionModel.get_peft_model(
            model, r=16, lora_alpha=16, lora_dropout=0,
            use_gradient_checkpointing="unsloth", random_state=3407)
        tag = f"{args.model}-baseline"
    else:
        lora_dir = ROOT / "outputs" / (args.run or f"{args.model}-jev") / "lora"
        if not lora_dir.exists():
            sys.exit(f"LoRA directory not found: {lora_dir}")
        model, tokenizer = FastDecisionModel.from_pretrained(
            model_name=str(lora_dir), max_seq_length=2048, load_in_4bit=True, local_files_only=True)
        tag = args.run or f"{args.model}-jev"

    test_items, _ = FastDecisionModel.build_dataset(ds["test"], tokenizer, model)
    print(f"[info] test items: {len(test_items)}")

    FastDecisionModel.for_inference(model)
    started = time.time()
    metrics = FastDecisionModel.evaluate(model, tokenizer, test_items)
    print(f"[info] evaluate() took {time.time() - started:.1f}s")

    result = {"tag": tag, "test_metrics": metrics, "n_items": len(test_items)}
    print(json.dumps(result, indent=2, default=str))

    out_dir = ROOT / "outputs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_metrics.json").write_text(json.dumps(result, indent=2, default=str))

    answers = FastDecisionModel.predict(
        model, tokenizer,
        "Hi, I was charged twice for invoice #4411. Please refund the duplicate today.",
        {
            "team": {"type": "choice", "instructions": "Which team should handle this?",
                     "criteria": {"billing": "invoices, payments, refunds",
                                  "technical": "bugs, outages, errors",
                                  "sales": "pricing, new plans"}},
            "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
        },
    )
    print(f"\n[example] team   -> {answers['team']['answer']} {answers['team']['probabilities']}")
    print(f"[example] refund -> {answers['refund']['answer']} {answers['refund']['probabilities']}")
    (out_dir / "example.json").write_text(json.dumps(answers, indent=2, default=str))


if __name__ == "__main__":
    main()
