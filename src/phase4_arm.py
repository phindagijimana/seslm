#!/usr/bin/env python3
"""Phase 4 arms that start after the 1.7B learning rate is frozen.

Arm B is the shuffled v2 train mixture, one weight per row. The 1.7B arm B
run is the winning learning-rate job. This script trains the other arm B
size, Qwen3-8B, and arm D at 1.7B.

Arm D walks the curriculum. Each stage trains for two epochs. From the second
stage on, the mixture is the new task plus an equal count of earlier rows,
sampled with the project seed. Weights carry forward. AdamW resets each
stage. Dev is scored after every stage. The test hash is scored once, at the
end of the arm.

    python3 src/phase4_arm.py --model Qwen3-8B --arm B
    python3 src/phase4_arm.py --model Qwen3-1.7B --arm D
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_baseline
import phase4_qlora as qlora

STAGES = (
    ("01_ontology", ("ontology_parent", "ontology_synonym")),
    ("02_diagnosis", ("swansea_diagnosis",)),
    ("03_semiology", ("semiology_localization",)),
    ("04_investigation", ("swansea_investigation",)),
    ("05_prescription", ("swansea_prescription",)),
    ("06_frequency", ("swansea_frequency",)),
)
LR_FILE = qlora.ROOT / "results" / "phase4" / "lr_select" / "LR.txt"


def read_lr() -> float:
    if not LR_FILE.exists():
        raise SystemExit(f"No frozen learning rate at {LR_FILE}.")
    for line in LR_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("lr:"):
            return float(line.split(":", 1)[1].strip())
    raise SystemExit(f"{LR_FILE} has no lr line")


def task_weights(rows: list[dict]) -> dict[str, dict]:
    counts = Counter(row["task"] for row in rows)
    return {
        task: {"rows": counts[task], "weight_per_row": 1.0}
        for task in sorted(counts)
    }


def stage_mixture(rows: list[dict], index: int) -> tuple[list[dict], dict]:
    name, tasks = STAGES[index]
    new_rows = [row for row in rows if row["task"] in tasks]
    if index == 0:
        info = {"stage": name, "new_rows": len(new_rows), "replay_rows": 0}
        return list(new_rows), info
    earlier = {task for _name, group in STAGES[:index] for task in group}
    pool = [row for row in rows if row["task"] in earlier]
    replay_n = min(len(pool), len(new_rows))
    drawn = random.Random(qlora.SEED + index).sample(pool, replay_n) if replay_n else []
    info = {
        "stage": name,
        "new_rows": len(new_rows),
        "replay_rows": len(drawn),
        "replay_rule": "as many earlier rows as new rows, seed 20261212 plus the stage index",
    }
    return list(new_rows) + drawn, info


def lora_state(model) -> dict:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.state_dict().items()
        if "lora_" in name
    }


def restore_lora(model, state: dict) -> None:
    current = model.state_dict()
    current.update(state)
    model.load_state_dict(current, strict=False)


def fit_epochs(model, tokenizer, rows: list[dict], directory: Path, lr: float, model_name: str) -> dict:
    if not rows:
        raise SystemExit(f"no rows for {directory}")
    encoded = [qlora.encode_row(tokenizer, row) for row in rows]
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    accum = qlora.GRAD_ACCUM
    steps_per_epoch = math.ceil(len(encoded) / accum)
    total_steps = steps_per_epoch * qlora.EPOCHS
    warmup_steps = max(1, int(total_steps * qlora.WARMUP)) if total_steps > 1 else 0
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr,
        weight_decay=qlora.WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    def scheduled(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        remain = max(1, total_steps - warmup_steps)
        return lr * max(0.0, 1.0 - float(step - warmup_steps) / float(remain))

    summaries = []
    step = 0
    optimizer.zero_grad(set_to_none=True)
    states = {}
    for epoch in range(1, qlora.EPOCHS + 1):
        generator = torch.Generator()
        generator.manual_seed(qlora.SEED + epoch)
        order = torch.randperm(len(encoded), generator=generator).tolist()
        pending = 0
        loss_sum = 0.0
        model.train()
        for row_index in order:
            batch = qlora.collate([encoded[row_index]], pad_id)
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            (loss / accum).backward()
            pending += 1
            loss_sum += float(loss.detach())
            if pending < accum:
                continue
            torch.nn.utils.clip_grad_norm_(
                [param for param in model.parameters() if param.requires_grad], 1.0
            )
            current_lr = scheduled(step)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 20 == 0:
                print(f"step {step} loss {loss_sum / pending:.4f} lr {current_lr:.6g}", flush=True)
            pending = 0
            loss_sum = 0.0
        if pending:
            torch.nn.utils.clip_grad_norm_(
                [param for param in model.parameters() if param.requires_grad], 1.0
            )
            current_lr = scheduled(step)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            print(f"step {step} loss {loss_sum / pending:.4f} lr {current_lr:.6g}", flush=True)
        epoch_dir = directory / f"epoch-{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        predictions = epoch_dir / "dev.jsonl"
        print(f"scoring dev after epoch {epoch}", flush=True)
        qlora.generate_split(model, tokenizer, "dev", predictions, model_name)
        report = qlora.score_predictions(predictions, "dev")
        summary = {"epoch": epoch, "mean": phase3_baseline.headline_mean(report)}
        (epoch_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
        print(f"epoch {epoch} dev mean {summary['mean']:.4f}", flush=True)
        summaries.append(summary)
        states[epoch] = lora_state(model)
    best = max(summaries, key=lambda item: item["mean"])
    restore_lora(model, states[best["epoch"]])
    del optimizer
    return {"best_epoch": best["epoch"], "best_mean": best["mean"], "epochs": summaries}


def score_test_once(model, tokenizer, directory: Path, model_name: str) -> None:
    marker = directory / "TEST_SCORED.txt"
    if marker.exists():
        print(f"test already scored: {marker}", flush=True)
        return
    predictions = directory / "test.jsonl"
    qlora.generate_split(model, tokenizer, "test", predictions, model_name)
    report = qlora.score_predictions(predictions, "test")
    marker.write_text(
        f"test mean: {phase3_baseline.headline_mean(report):.4f}\n",
        encoding="utf-8",
    )
    print("This scores the v2 test hash once for this arm.", flush=True)


def train_arm_b(model_name: str, lr: float) -> None:
    directory = qlora.ROOT / "results" / "phase4" / "arm_b" / model_name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "TEST_SCORED.txt").exists():
        print(f"arm B already finished: {directory}", flush=True)
        return
    rows = phase3_baseline.gold_rows("train", None)
    recipe = {
        "arm": "B",
        "model": model_name,
        "lr": lr,
        "mixture": "shuffled v2 train",
        "weight": "1 per row",
        "tasks": task_weights(rows),
        "epochs": qlora.EPOCHS,
        "rank": qlora.RANK,
        "alpha": qlora.ALPHA,
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
    }
    (directory / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recipe), flush=True)
    tokenizer = qlora.load_tokenizer(model_name)
    model = qlora.load_student(tokenizer, model_name)
    summary = fit_epochs(model, tokenizer, rows, directory, lr, model_name)
    (directory / "done.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    score_test_once(model, tokenizer, directory, model_name)


def load_arm_d_model(directory: Path, tokenizer, model_name: str):
    """Continue from the last finished stage. A fresh adapter is the first stage."""
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    last = None
    for name, _tasks in STAGES:
        done = directory / name / "done.json"
        if not done.exists():
            break
        info = json.loads(done.read_text(encoding="utf-8"))
        last = directory / name / f"epoch-{info['best_epoch']}"
    if last is None:
        return qlora.load_student(tokenizer, model_name)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        qlora.ROOT / "models" / model_name,
        local_files_only=True,
        quantization_config=quant,
        device_map={"": "cuda"},
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    print(f"continuing arm D from {last}", flush=True)
    model = PeftModel.from_pretrained(base, last, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    return model


def train_arm_d(model_name: str, lr: float) -> None:
    directory = qlora.ROOT / "results" / "phase4" / "arm_d" / model_name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "TEST_SCORED.txt").exists():
        print(f"arm D already finished: {directory}", flush=True)
        return
    rows = phase3_baseline.gold_rows("train", None)
    recipe = {
        "arm": "D",
        "model": model_name,
        "lr": lr,
        "order": [name for name, _tasks in STAGES],
        "replay": "from stage 02, sample as many earlier rows as the new stage has",
        "stage_07": "left inside stages 01-06. The source files do not split those rows out.",
        "weight": "1 per row",
        "tasks": task_weights(rows),
        "epochs_per_stage": qlora.EPOCHS,
        "weights_carry_forward": True,
        "adamw_resets_each_stage": True,
        "rank": qlora.RANK,
        "alpha": qlora.ALPHA,
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
    }
    (directory / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recipe), flush=True)
    tokenizer = qlora.load_tokenizer(model_name)
    model = load_arm_d_model(directory, tokenizer, model_name)
    stage_summaries = []
    for index, (name, _tasks) in enumerate(STAGES):
        stage_dir = directory / name
        done = stage_dir / "done.json"
        if done.exists():
            print(f"stage {name} already done", flush=True)
            stage_summaries.append(json.loads(done.read_text(encoding="utf-8")))
            continue
        mixture, info = stage_mixture(rows, index)
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "mixture.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(info), flush=True)
        summary = fit_epochs(model, tokenizer, mixture, stage_dir, lr, model_name)
        summary.update(info)
        done.write_text(json.dumps(summary) + "\n", encoding="utf-8")
        stage_summaries.append(summary)
    (directory / "done.json").write_text(json.dumps(stage_summaries, indent=2) + "\n", encoding="utf-8")
    score_test_once(model, tokenizer, directory, model_name)


def point_arm_b_at_winner() -> None:
    """The 1.7B shuffled run is arm B. Record the pointer. Do not retrain it."""
    lr = read_lr()
    tag = qlora.lr_tag(lr)
    winner = json.loads((qlora.RESULTS / tag / "done.json").read_text(encoding="utf-8"))
    directory = qlora.ROOT / "results" / "phase4" / "arm_b" / "Qwen3-1.7B"
    directory.mkdir(parents=True, exist_ok=True)
    pointer = {
        "arm": "B",
        "model": "Qwen3-1.7B",
        "note": "This is the winning shuffled learning-rate run. It was not trained again.",
        "lr": lr,
        "best_epoch": winner["best_epoch"],
        "best_mean": winner["best_mean"],
        "adapter": winner["best_adapter"],
        "weight": "1 per row",
    }
    (directory / "POINTER.json").write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pointer), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train one Phase 4 arm at the frozen learning rate")
    parser.add_argument("--model", choices=("Qwen3-1.7B", "Qwen3-8B"))
    parser.add_argument("--arm", choices=("B", "D"))
    parser.add_argument("--point-arm-b", action="store_true")
    args = parser.parse_args()
    if args.point_arm_b:
        point_arm_b_at_winner()
        return 0
    if args.model is None or args.arm is None:
        raise SystemExit("Pass --model and --arm, or --point-arm-b.")
    lr = read_lr()
    if args.arm == "B":
        if args.model == "Qwen3-1.7B":
            point_arm_b_at_winner()
            return 0
        train_arm_b(args.model, lr)
        return 0
    train_arm_d(args.model, lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
