#!/usr/bin/env python3
"""Score frozen Qwen3 checkpoints on v2. No weight update.

Thinking is off. Decoding is greedy. The prompt is chosen on Qwen3-0.6B dev
between two instruction wordings, then that wording is frozen. Each size
scores the v2 test hash once.

    python3 src/phase3_baseline.py --model Qwen3-0.6B --choose-prompt
    python3 src/phase3_baseline.py --model Qwen3-1.7B --split dev --prompt frozen
    python3 src/phase3_baseline.py --model Qwen3-1.7B --split test --prompt frozen

Predictions are JSONL with task, source_id, and target, which is what
src/score_v2.py reads. Run this on a GPU node.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_v2

ROOT = score_v2.ROOT
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "phase3"
PROMPT_FILE = RESULTS / "PROMPT.txt"
PROMPTS = ("schema", "schema_vocab")
TASKS = (
    "semiology_localization",
    "swansea_diagnosis",
    "swansea_investigation",
    "swansea_prescription",
    "swansea_frequency",
    "ontology_parent",
    "ontology_synonym",
)
HEADLINES = (
    ("semiology", "set_f1"),
    ("swansea", "field_f1"),
    ("ontology_parent", "set_f1"),
    ("ontology_synonym", "set_f1"),
)


def system_text() -> str:
    return (
        "Reply with one JSON object and no other text. "
        "Replace every <placeholder> from the input. Do not leave angle brackets or empty strings in the answer. "
        "Drop a list item you cannot fill, and leave a list empty when the input does not contain that field. "
        "This records agreement with a source annotation. It is not a diagnosis."
    )


def region_names() -> list[str]:
    return sorted(score_v2.load_lobes())


def shape_for(task: str, vocab: bool) -> str:
    if task == "semiology_localization":
        lines = [
            '{"regions":[{"column":"<region name>","count":1}]}',
            "Use a column only when the semiology is linked to that region.",
            "Do not include Reported Localisation or the certainty sentence.",
        ]
        if vocab:
            names = region_names()
            lines.append("column is one of these names:")
            lines.extend(names)
        return "\n".join(lines)
    if task == "swansea_diagnosis":
        return "\n".join(
            [
                '{"diagnosis":[{"text":"<span>","DiagCategory":"Epilepsy","Negation":"Affirmed"}],'
                '"seizure_type":[{"text":"<span>","DiagCategory":"MultipleSeizures","Negation":"Affirmed"}],'
                '"cause":[{"text":"<span>","Negation":"Affirmed"}]}',
                "DiagCategory on a diagnosis span is Epilepsy.",
                "DiagCategory on a seizure-type span is SingleSeizure or MultipleSeizures.",
                "Negation is Affirmed or Negated.",
            ]
        )
    if task == "swansea_investigation":
        return "\n".join(
            [
                '{"investigation":[{"text":"<study>","MRI_Performed":"Yes","MRI_Results":"Abnormal",'
                '"EEG_Performed":"Yes","EEG_Results":"Abnormal","EEG_Type":"SleepDeprived",'
                '"CT_Performed":"Yes","CT_Results":"Abnormal"}]}',
                "Keep only the keys the letter supports.",
                "Performed is Yes when the study is stated. Results are Normal or Abnormal.",
            ]
        )
    if task == "swansea_prescription":
        return "\n".join(
            [
                '{"drug":[{"text":"<prescription span>","DrugName":"<name>","DrugDose":"<number>","DoseUnit":"mg","Frequency":"<per day>"}]}',
                "DrugDose is the number. DoseUnit is mg or g.",
                "Frequency is the count per day, or As_Required.",
            ]
        )
    if task == "swansea_frequency":
        return "\n".join(
            [
                '{"frequency":[{"text":"<span>","NumberOfSeizures":"<count>","LowerNumberOfSeizures":"<low>",'
                '"UpperNumberOfSeizures":"<high>","TimePeriod":"Month","NumberOfTimePeriods":"<count>",'
                '"LowerNumberOfTimePeriods":"<low>","UpperNumberOfTimePeriods":"<high>",'
                '"FrequencyChange":"<change>","Negation":"Affirmed"}]}',
                "Keep only the keys the letter supports.",
                "TimePeriod is Day, Week, Month, or Year.",
                "FrequencyChange is Increased, Decreased, Same, Frequent, or Infrequent.",
            ]
        )
    if task == "ontology_parent":
        return '{"parents":[{"parent_id":"<parent id>","parent_label":"<parent name>"}]}'
    if task == "ontology_synonym":
        return '{"synonyms":[{"synonym":"<synonym>"}]}'
    raise SystemExit(f"unknown task {task}")


def user_text(row: dict, prompt_name: str) -> str:
    vocab = prompt_name == "schema_vocab"
    return (
        row["input"].rstrip()
        + "\n\nReturn JSON only, with this shape:\n"
        + shape_for(row["task"], vocab)
    )


def gold_rows(split: str, limit: int | None) -> list[dict]:
    rows = score_v2.load_gold(split)
    rows = [row for row in rows if row["task"] in TASKS]
    if limit is not None:
        rows = rows[:limit]
    return rows


def prediction_path(model: str, prompt_name: str, split: str, limit: int | None) -> Path:
    name = f"{split}.jsonl" if limit is None else f"{split}.limit{limit}.jsonl"
    path = RESULTS / model / prompt_name / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_done(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    found = {}
    for row in score_v2.read_jsonl(path):
        found[(row.get("task", ""), row.get("source_id", ""))] = row
    return found


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[: -3]
        cleaned = cleaned.strip()
    start = cleaned.find("{")
    if start < 0:
        return {}
    try:
        obj, _end = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError:
        return {}
    return obj if isinstance(obj, dict) else {}


def load_model(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = MODELS / model_name
    if not (path / "config.json").exists():
        raise SystemExit(f"missing checkpoint {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda"},
    )
    model.eval()
    for name in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, name):
            setattr(model.generation_config, name, None)
    return tokenizer, model


def generate_rows(model_name: str, prompt_name: str, split: str, limit: int | None, loaded=None) -> Path:
    import torch

    rows = gold_rows(split, limit)
    out = prediction_path(model_name, prompt_name, split, limit)
    done = read_done(out)
    pending = [row for row in rows if (row["task"], row["source_id"]) not in done]
    print(
        f"{model_name} {prompt_name} {split}: {len(rows)} rows, {len(done)} already written, {len(pending)} to generate",
        flush=True,
    )
    if not pending:
        return out
    tokenizer, model = loaded if loaded is not None else load_model(model_name)
    with out.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(pending, start=1):
            messages = [
                {"role": "system", "content": system_text()},
                {"role": "user", "content": user_text(row, prompt_name)},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            end_ids = [tokenizer.eos_token_id]
            im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0 and im_end not in end_ids:
                end_ids.append(im_end)
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=1024,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=end_ids,
                )
            new_tokens = output[0, encoded["input_ids"].shape[1] :]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            record = {
                "task": row["task"],
                "source_id": row["source_id"],
                "target": extract_json(text),
                "model": model_name,
                "prompt": prompt_name,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 25 == 0 or index == len(pending):
                print(f"  wrote {index}/{len(pending)} {row['task']}", flush=True)
    return out


def score_file(path: Path, split: str) -> dict:
    gold = score_v2.load_gold(split)
    report = score_v2.score_split(gold, score_v2.read_jsonl(path), score_v2.load_lobes())
    text = score_v2.format_report(split, report, gold_check=False)
    score_path = path.with_suffix(".score.txt")
    score_path.write_text(text, encoding="utf-8")
    (path.with_suffix(".score.json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return report


def headline_mean(report: dict) -> float:
    values = []
    for block, key in HEADLINES:
        value = report[block][key]
        values.append(0.0 if value is None else float(value))
    return sum(values) / len(values)


def choose_prompt(model_name: str, limit: int | None, loaded=None) -> str:
    if model_name != "Qwen3-0.6B":
        raise SystemExit("The prompt is chosen on Qwen3-0.6B dev, then frozen for the other sizes.")
    if PROMPT_FILE.exists() and limit is None:
        chosen = frozen_prompt()
        print(f"prompt already frozen: {chosen}", flush=True)
        return chosen
    scored = {}
    for prompt_name in PROMPTS:
        path = generate_rows(model_name, prompt_name, "dev", limit, loaded)
        if limit is None:
            scored[prompt_name] = score_file(path, "dev")
        else:
            print(f"limit {limit}: selection scores are not written", flush=True)
            return prompt_name
    ranking = sorted(scored, key=lambda name: headline_mean(scored[name]), reverse=True)
    winner = ranking[0]
    if abs(headline_mean(scored[ranking[0]]) - headline_mean(scored[ranking[1]])) < 1e-6:
        winner = "schema_vocab"
    lines = [
        f"prompt: {winner}",
        "chosen_on: Qwen3-0.6B dev",
        "rule: mean of semiology set F1, swansea field F1, ontology parent set F1, ontology synonym set F1",
        "tie: schema_vocab",
    ]
    for name in PROMPTS:
        lines.append(f"{name}_mean: {headline_mean(scored[name]):.4f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    PROMPT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return winner


def frozen_prompt() -> str:
    if not PROMPT_FILE.exists():
        raise SystemExit(f"No frozen prompt at {PROMPT_FILE}. Run --choose-prompt on Qwen3-0.6B first.")
    for line in PROMPT_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("prompt:"):
            name = line.split(":", 1)[1].strip()
            if name not in PROMPTS:
                raise SystemExit(f"frozen prompt {name!r} is not one of {PROMPTS}")
            return name
    raise SystemExit(f"{PROMPT_FILE} has no prompt line")


def test_marker(model_name: str) -> Path:
    return RESULTS / model_name / "TEST_SCORED.txt"


def write_table() -> None:
    lines = [
        "| Model | Prompt | Split | Semiology set F1 | Lobe macro F1 | Swansea field F1 | Parent set F1 | Synonym set F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    found = False
    for model in ("Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"):
        for prompt_name in PROMPTS:
            for split in ("dev", "test"):
                path = RESULTS / model / prompt_name / f"{split}.score.json"
                if not path.exists():
                    continue
                found = True
                report = json.loads(path.read_text(encoding="utf-8"))
                cells = []
                for block, key in (
                    ("semiology", "set_f1"),
                    ("semiology", "lobe_macro_f1"),
                    ("swansea", "field_f1"),
                    ("ontology_parent", "set_f1"),
                    ("ontology_synonym", "set_f1"),
                ):
                    value = report[block][key]
                    cells.append("n/a" if value is None else f"{value:.4f}")
                lines.append(f"| {model} | {prompt_name} | {split} | " + " | ".join(cells) + " |")
    if not found:
        return
    table = RESULTS / "TABLE.md"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {table}", flush=True)


def finish_test(model_name: str, prompt_name: str, path: Path) -> None:
    marker = test_marker(model_name)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"prompt: {prompt_name}\npredictions: {path}\n", encoding="utf-8")
    print("This call scores the v2 test hash. The plan scores each test hash once.", flush=True)


def score_one(model_name: str, prompt_name: str, split: str, limit: int | None, loaded=None) -> Path:
    if split == "test":
        if limit is not None:
            raise SystemExit("A limited run does not score the test hash.")
        marker = test_marker(model_name)
        if marker.exists():
            print(f"{model_name} test hash was already scored: {marker}", flush=True)
            return marker
    path = generate_rows(model_name, prompt_name, split, limit, loaded)
    if limit is not None:
        print(f"smoke predictions: {path}", flush=True)
        return path
    score_file(path, split)
    if split == "test":
        finish_test(model_name, prompt_name, path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 frozen Qwen3 baselines on v2")
    parser.add_argument("--model", required=True, choices=("Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--prompt", choices=("schema", "schema_vocab", "frozen"), default="schema")
    parser.add_argument("--choose-prompt", action="store_true", help="Score both prompts on dev at 0.6B and freeze one")
    parser.add_argument("--then-test", action="store_true", help="After dev, score the frozen prompt on test once")
    parser.add_argument("--limit", type=int, default=None, help="First N rows, for a smoke run. Does not freeze a prompt or score test")
    parser.add_argument("--print-prompt", action="store_true", help="Print one user prompt and exit")
    args = parser.parse_args()
    if args.print_prompt:
        row = gold_rows("dev", 1)[0]
        print(system_text())
        print("---")
        print(user_text(row, args.prompt if args.prompt != "frozen" else "schema"))
        return 0
    loaded = None
    needs_weights = args.limit is None or not args.choose_prompt
    if needs_weights and (args.choose_prompt or args.then_test or args.split):
        loaded = load_model(args.model)
    if args.choose_prompt:
        winner = choose_prompt(args.model, args.limit, loaded)
        if args.then_test and args.limit is None:
            score_one(args.model, winner, "test", None, loaded)
        write_table()
        return 0
    prompt_name = frozen_prompt() if args.prompt == "frozen" else args.prompt
    if args.split == "test" and args.prompt != "frozen":
        raise SystemExit("Test is scored only with --prompt frozen, after dev has chosen the wording.")
    if args.then_test:
        if args.prompt != "frozen":
            raise SystemExit("--then-test uses the frozen prompt.")
        score_one(args.model, prompt_name, "dev", None, loaded)
        score_one(args.model, prompt_name, "test", None, loaded)
        write_table()
        return 0
    score_one(args.model, prompt_name, args.split, args.limit, loaded)
    write_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
