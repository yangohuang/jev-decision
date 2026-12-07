#!/usr/bin/env python
"""Break test accuracy down by workflow, question type and question.

Overall accuracy hides where a decision model actually fails. This script
reuses unsloth's internal ``_decision_logits`` so the numbers line up with
``FastDecisionModel.evaluate``, then groups them by the fields of the
underlying record.

``_decision_logits`` expands each record into one entry per question, in
row-major order, following the key order of the record's ``questions`` dict.
The resulting entry carries ``row`` (record index) and ``qtype``
(0 = choice, 1 = noul, 2 = score).

Usage:
    python scripts/breakdown.py --model Qwen3.5-4B --run Qwen3.5-4B-jev-ep4
    python scripts/breakdown.py --model Qwen3.5-4B --baseline
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("JEV_DATA_DIR", ROOT / "data" / "typed-decisions" / "all"))
MS_CACHE = Path(os.environ.get("MODELSCOPE_CACHE", Path.home() / ".cache" / "modelscope"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

QTYPE = {0: "choice", 1: "noul", 2: "score"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen3.5-0.8B",
                   choices=["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B"])
    p.add_argument("--run", default="Qwen3.5-0.8B-jev")
    p.add_argument("--baseline", action="store_true")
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


def report(title, groups):
    print(f"\n=== {title} ===")
    for key in sorted(groups):
        values = groups[key]
        print(f"  {key:<42} n={len(values):>4}  acc={np.mean(values):.3f}")


def main():
    args = parse_args()
    base = find_snapshot(args.model)
    if not base:
        sys.exit(f"base model not found: unsloth/{args.model}")

    test_parquet = DATA_DIR / "test-00000-of-00001.parquet"
    if not test_parquet.exists():
        sys.exit(f"dataset file missing: {test_parquet}")

    from datasets import load_dataset
    from unsloth import FastDecisionModel
    from unsloth.models.decision import _decision_logits, _served_temperatures
    import torch

    ds = load_dataset("parquet", data_files={"test": str(test_parquet)})["test"]

    if args.baseline:
        model, tok = FastDecisionModel.from_pretrained(
            model_name=base, max_seq_length=2048, load_in_4bit=True, local_files_only=True)
        model = FastDecisionModel.get_peft_model(
            model, r=16, lora_alpha=16, lora_dropout=0,
            use_gradient_checkpointing="unsloth", random_state=3407)
        tag = f"{args.model}-baseline"
    else:
        lora = ROOT / "outputs" / args.run / "lora"
        if not lora.exists():
            sys.exit(f"LoRA directory not found: {lora}")
        model, tok = FastDecisionModel.from_pretrained(
            model_name=str(lora), max_seq_length=2048, load_in_4bit=True, local_files_only=True)
        tag = args.run

    records, _ = FastDecisionModel.build_dataset(ds, tok, model)
    FastDecisionModel.for_inference(model)
    logits, items = _decision_logits(model, tok, records)
    temperatures = _served_temperatures(model.decision_config, logits, items)

    groups = {name: defaultdict(list) for name in ("workflow", "type", "question", "workflow_type")}
    calibration = defaultdict(list)
    correctness = []

    for z, item, temperature in zip(logits, items, temperatures):
        log_p = torch.log_softmax(z / temperature, -1)
        correct = int(log_p.argmax()) == item["label"]
        correctness.append(correct)

        record = ds[int(item["row"])]
        qtype = QTYPE.get(int(item["qtype"]), str(item["qtype"]))
        groups["workflow"][record["workflow"]].append(correct)
        groups["type"][qtype].append(correct)
        groups["workflow_type"][f"{record['workflow']}/{qtype}"].append(correct)
        calibration[qtype].append((float(log_p.exp().max()), correct))

    # Entries for one record are contiguous and ordered like the questions dict.
    by_row = defaultdict(list)
    for index, item in enumerate(items):
        by_row[int(item["row"])].append(index)
    for row, indices in by_row.items():
        record = ds[row]
        names = list(json.loads(record["questions"]).keys())
        for position, index in enumerate(indices):
            if position >= len(names):
                continue
            log_p = torch.log_softmax(logits[index] / temperatures[index], -1)
            correct = int(log_p.argmax()) == items[index]["label"]
            groups["question"][f"{record['workflow']}/{names[position]}"].append(correct)

    print(f"\n######## {tag}  overall acc = {np.mean(correctness):.4f}  n={len(items)}")
    report("by workflow", groups["workflow"])
    report("by type", groups["type"])
    report("by workflow/type", groups["workflow_type"])
    report("by question", groups["question"])

    print("\n=== calibration by type (mean confidence vs accuracy) ===")
    for qtype, values in calibration.items():
        conf = np.array([v[0] for v in values])
        acc = np.array([v[1] for v in values])
        print(f"  {qtype:<8} n={len(conf):>4}  conf={conf.mean():.3f}  "
              f"acc={acc.mean():.3f}  gap={conf.mean() - acc.mean():+.3f}")

    out_dir = ROOT / "outputs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        name: {key: {"n": len(values), "acc": float(np.mean(values))}
               for key, values in group.items()}
        for name, group in groups.items()
    }
    (out_dir / "breakdown.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n[info] breakdown -> {out_dir / 'breakdown.json'}")


if __name__ == "__main__":
    main()
