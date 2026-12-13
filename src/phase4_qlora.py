#!/usr/bin/env python3
"""Choose the QLoRA learning rate at Qwen3-1.7B.

Two runs, 1e-4 and 2e-4. Rank 16, alpha 32, seven projection matrices,
weight decay 0.01, warmup 0.03, B starts at zero. Loss is cross-entropy on
the target JSON only. The mixture is the shuffled v2 train split. Dev picks
the learning rate. The test hash is scored once, for the winner only.

    python3 src/phase4_qlora.py --check-example
    python3 src/phase4_qlora.py --lr 1e-4
    python3 src/phase4_qlora.py --lr 2e-4

This does not edit v1 or v2, and it does not score both learning rates on test.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_baseline
import score_v2

ROOT = score_v2.ROOT
RESULTS = ROOT / "results" / "phase4" / "lr_select"
MODEL_NAME = "Qwen3-1.7B"
PROMPT_NAME = "schema_vocab"
ALLOWED_LRS = (1e-4, 2e-4)
RANK = 16
ALPHA = 32
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
WEIGHT_DECAY = 0.01
WARMUP = 0.03
EPOCHS = 2
BATCH = 1
GRAD_ACCUM = 8
SEED = 20261212
MAX_NEW_TOKENS = 1024


def lr_tag(lr: float) -> str:
    if abs(lr - 1e-4) < 1e-12:
        return "1e-4"
    if abs(lr - 2e-4) < 1e-12:
        return "2e-4"
    raise SystemExit("The learning-rate pair is 1e-4 and 2e-4. No other rate is part of this run.")


def target_json(row: dict) -> str:
    return json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))


def prompt_text(tokenizer, row: dict) -> str:
    messages = [
        {"role": "system", "content": phase3_baseline.system_text()},
        {"role": "user", "content": phase3_baseline.user_text(row, PROMPT_NAME)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_row(tokenizer, row: dict) -> dict:
    prompt = prompt_text(tokenizer, row)
    completion = target_json(row) + "<|im_end|>"
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    completion_ids = tokenizer(completion, add_special_tokens=False).input_ids
    input_ids = prompt_ids + completion_ids
    if len(input_ids) > 32768:
        raise SystemExit(f"row {row['task']} {row['source_id']} is longer than the Qwen3 context")
    return {
        "input_ids": input_ids,
        "labels": [-100] * len(prompt_ids) + completion_ids,
        "attention_mask": [1] * len(input_ids),
        "n_prompt": len(prompt_ids),
        "n_target": len(completion_ids),
    }


def load_tokenizer(model_name: str = MODEL_NAME):
    from transformers import AutoTokenizer

    path = ROOT / "models" / model_name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def check_example() -> None:
    tokenizer = load_tokenizer()
    rows = phase3_baseline.gold_rows("train", None) + phase3_baseline.gold_rows("dev", None)
    lengths = []
    longest = None
    for row in rows:
        encoded = encode_row(tokenizer, row)
        lengths.append(len(encoded["input_ids"]))
        if longest is None or lengths[-1] > longest[0]:
            longest = (lengths[-1], row, encoded)
    lengths.sort()
    assert longest is not None
    _length, row, encoded = longest
    label_ids = [token for token in encoded["labels"] if token != -100]
    decoded = tokenizer.decode(label_ids, skip_special_tokens=False)
    print(f"rows {len(rows)}")
    print(f"tokens min {lengths[0]} p50 {lengths[len(lengths)//2]} p95 {lengths[int(len(lengths)*0.95)]} max {lengths[-1]}")
    print(f"longest task {row['task']} prompt_tokens {encoded['n_prompt']} target_tokens {encoded['n_target']}")
    print("decoded label starts:", decoded[:240].replace("\n", "\\n"))
    if not decoded.startswith("{") or "<|im_end|>" not in decoded:
        raise SystemExit("the loss tokens are not the target JSON plus the end marker")
    if encoded["n_prompt"] < 8 or encoded["n_target"] < 2:
        raise SystemExit("the prompt or the target is unexpectedly empty")
    print("check-example: loss is on the target JSON")


def load_student(tokenizer, model_name: str = MODEL_NAME):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    path = ROOT / "models" / model_name
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        quantization_config=quant,
        device_map={"": "cuda"},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    adapter = LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(TARGETS),
    )
    model = get_peft_model(model, adapter)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    b_norm = 0.0
    for name, param in model.named_parameters():
        if "lora_B" in name:
            b_norm += float(param.detach().abs().sum())
    if b_norm != 0.0:
        raise SystemExit(f"LoRA B did not start at zero (abs sum {b_norm})")
    model.print_trainable_parameters()
    return model


def collate(features: list[dict], pad_id: int) -> dict:
    width = max(len(feature["input_ids"]) for feature in features)
    input_ids, labels, attention = [], [], []
    for feature in features:
        pad = width - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [pad_id] * pad)
        labels.append(feature["labels"] + [-100] * pad)
        attention.append(feature["attention_mask"] + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def generate_split(model, tokenizer, split: str, out_path: Path, model_name: str = MODEL_NAME) -> None:
    rows = phase3_baseline.gold_rows(split, None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.config.use_cache = True
    end_ids = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in end_ids:
        end_ids.append(im_end)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            prompt = prompt_text(tokenizer, row)
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=end_ids,
                )
            new_tokens = output[0, encoded["input_ids"].shape[1] :]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            record = {
                "task": row["task"],
                "source_id": row["source_id"],
                "target": phase3_baseline.extract_json(text),
                "model": model_name,
                "prompt": PROMPT_NAME,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 25 == 0 or index == len(rows):
                print(f"  generated {index}/{len(rows)} {split} {row['task']}", flush=True)
    model.config.use_cache = False
    model.train()


def score_predictions(path: Path, split: str) -> dict:
    gold = score_v2.load_gold(split)
    report = score_v2.score_split(gold, score_v2.read_jsonl(path), score_v2.load_lobes())
    text = score_v2.format_report(split, report, gold_check=False)
    path.with_suffix(".score.txt").write_text(text, encoding="utf-8")
    path.with_suffix(".score.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return report


def run_dir(tag: str) -> Path:
    path = RESULTS / tag
    path.mkdir(parents=True, exist_ok=True)
    return path


def train_one(lr: float, max_steps: int | None, limit: int | None) -> Path:
    from transformers import Trainer, TrainerCallback, TrainingArguments

    tag = lr_tag(lr)
    directory = run_dir(tag)
    done = directory / "done.json"
    if done.exists() and max_steps is None and limit is None:
        print(f"{tag} already trained: {done}", flush=True)
        return directory
    tokenizer = load_tokenizer()
    train_rows = phase3_baseline.gold_rows("train", limit)
    encoded = [encode_row(tokenizer, row) for row in train_rows]
    n_target = sum(item["n_target"] for item in encoded)
    n_tokens = sum(len(item["input_ids"]) for item in encoded)
    longest = max(len(item["input_ids"]) for item in encoded)
    started = time.time()
    accum_steps = 1 if max_steps is not None else GRAD_ACCUM
    steps_per_epoch = math.ceil(len(encoded) / accum_steps)
    total_steps = max_steps if max_steps is not None else steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(total_steps * WARMUP)) if total_steps > 1 else 0
    recipe = {
        "model": MODEL_NAME,
        "prompt": PROMPT_NAME,
        "lr": lr,
        "rank": RANK,
        "alpha": ALPHA,
        "dropout": 0.0,
        "targets": list(TARGETS),
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP,
        "scheduler": "linear warmup then linear decay",
        "epochs": EPOCHS,
        "batch": BATCH,
        "grad_accum": accum_steps,
        "effective_batch": BATCH * accum_steps,
        "optimizer": "adamw_torch",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "max_grad_norm": 1.0,
        "seed": SEED,
        "quantization": "nf4-double-quant-bf16",
        "loss": "cross-entropy on target JSON tokens, prompt masked",
        "mixture": "shuffled v2 train",
        "longest_train_tokens": longest,
        "train_rows": len(encoded),
        "target_tokens": n_target,
        "train_tokens": n_tokens,
        "optimizer_steps": total_steps,
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
    }
    (directory / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recipe), flush=True)
    model = load_student(tokenizer)
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    def scheduled(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        remain = max(1, total_steps - warmup_steps)
        return lr * max(0.0, 1.0 - float(step - warmup_steps) / float(remain))

    def score_epoch(epoch: int) -> None:
        epoch_dir = directory / f"epoch-{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        predictions = epoch_dir / "dev.jsonl"
        print(f"scoring dev after epoch {epoch}", flush=True)
        generate_split(model, tokenizer, "dev", predictions)
        report = score_predictions(predictions, "dev")
        summary = {"epoch": epoch, "mean": phase3_baseline.headline_mean(report), "report": report}
        (epoch_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
        print(f"epoch {epoch} dev mean {summary['mean']:.4f}", flush=True)

    step = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, EPOCHS + 1):
        generator = torch.Generator()
        generator.manual_seed(SEED + epoch)
        order = torch.randperm(len(encoded), generator=generator).tolist()
        pending = 0
        loss_sum = 0.0
        model.train()
        for row_index in order:
            batch = collate([encoded[row_index]], pad_id)
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            (loss / accum_steps).backward()
            pending += 1
            loss_sum += float(loss.detach())
            if pending < accum_steps:
                continue
            torch.nn.utils.clip_grad_norm_(
                [param for param in model.parameters() if param.requires_grad],
                1.0,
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
            if max_steps is not None and step >= max_steps:
                break
        if pending and max_steps is None:
            torch.nn.utils.clip_grad_norm_(
                [param for param in model.parameters() if param.requires_grad],
                1.0,
            )
            current_lr = scheduled(step)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            print(f"step {step} loss {loss_sum / pending:.4f} lr {current_lr:.6g}", flush=True)
        if max_steps is not None:
            break
        score_epoch(epoch)
    del optimizer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if max_steps is not None or limit is not None:
        print("smoke step finished; no dev score and no test score", flush=True)
        return directory
    summaries = []
    for epoch in (1, 2):
        summary_path = directory / f"epoch-{epoch}" / "summary.json"
        if not summary_path.exists():
            raise SystemExit(f"missing {summary_path}")
        summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
    best = max(summaries, key=lambda item: item["mean"])
    record = {
        "lr": lr,
        "tag": tag,
        "best_epoch": best["epoch"],
        "best_mean": best["mean"],
        "epochs": [{"epoch": item["epoch"], "mean": item["mean"]} for item in summaries],
        "seconds": round(time.time() - started, 1),
        "best_adapter": str(directory / f"epoch-{best['epoch']}"),
    }
    done.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record), flush=True)
    return directory


def maybe_choose() -> None:
    records = []
    for lr in ALLOWED_LRS:
        path = RESULTS / lr_tag(lr) / "done.json"
        if not path.exists():
            print(f"waiting for {path.name} under {path.parent.name}", flush=True)
            return
        records.append(json.loads(path.read_text(encoding="utf-8")))
    choice_path = RESULTS / "LR.txt"
    marker = RESULTS / "TEST_SCORED.txt"
    if marker.exists():
        print(f"winner already scored on test: {marker}", flush=True)
        return
    import fcntl

    RESULTS.mkdir(parents=True, exist_ok=True)
    lock_path = RESULTS / "choose.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            print(f"winner already scored on test: {marker}", flush=True)
            return
        ranked = sorted(records, key=lambda item: item["best_mean"], reverse=True)
        winner = ranked[0]
        if abs(ranked[0]["best_mean"] - ranked[1]["best_mean"]) < 1e-4:
            winner = next(item for item in records if abs(item["lr"] - 1e-4) < 1e-15)
            tie = "within 1e-4, keep 1e-4"
        else:
            tie = "higher dev mean"
        lines = [
            f"lr: {winner['lr']}",
            f"tag: {winner['tag']}",
            f"epoch: {winner['best_epoch']}",
            f"dev_mean: {winner['best_mean']:.4f}",
            "rule: mean of semiology set F1, swansea field F1, parent set F1, synonym set F1",
            f"tie: {tie}",
            "test: scored once for this adapter",
        ]
        for item in records:
            lines.append(f"{item['tag']}_mean: {item['best_mean']:.4f} epoch {item['best_epoch']}")
        choice_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)
        adapter = Path(winner["best_adapter"])
        score_winner(adapter, winner["tag"])
        marker.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_winner(adapter: Path, tag: str) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    tokenizer = load_tokenizer()
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        ROOT / "models" / MODEL_NAME,
        local_files_only=True,
        quantization_config=quant,
        device_map={"": "cuda"},
    )
    model = PeftModel.from_pretrained(base, adapter)
    out = RESULTS / tag / "test.jsonl"
    print(f"scoring test once with {adapter}", flush=True)
    generate_split(model, tokenizer, "test", out)
    report = score_predictions(out, "test")
    print("This scores the v2 test hash once for the chosen 1.7B adapter.", flush=True)
    print(f"test mean {phase3_baseline.headline_mean(report):.4f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen3-1.7B QLoRA learning-rate pair")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--check-example", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--choose-only", action="store_true")
    args = parser.parse_args()
    if args.check_example:
        check_example()
        return 0
    if args.choose_only:
        maybe_choose()
        return 0
    if args.lr is None:
        raise SystemExit("Pass --lr 1e-4 or --lr 2e-4.")
    train_one(args.lr, args.max_steps, args.limit)
    if args.max_steps is None and args.limit is None:
        maybe_choose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
