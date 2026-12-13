#!/usr/bin/env python3
"""Score v2 rows with the metrics declared before any model run.

Training loss is not this score. Semiology is set F1 on region column names,
then a macro average over top-level lobes. Swansea is field F1, and each
letter contributes one number. Ontology is set F1 on parent ids and on
synonym strings. The certainty sentence and Reported Localisation prose are
not scored. A parent label is not credit when the parent id is wrong.

    python3 src/score_v2.py --self-test
    python3 src/score_v2.py --check-gold --split dev
    python3 src/score_v2.py --predictions preds.jsonl --split dev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "epi_bench" / "layer_a_v2"
INSTRUCT = ROOT / "data" / "epi_instruct_v2"

DIAGNOSIS_CATEGORIES = {"Epilepsy"}
SEIZURE_CATEGORIES = {"SingleSeizure", "MultipleSeizures"}
SWANSEA_TASKS = {
    "swansea_diagnosis",
    "swansea_investigation",
    "swansea_prescription",
    "swansea_frequency",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gold_paths(split: str) -> list[Path]:
    directory = BENCH if split == "test" else INSTRUCT
    if not directory.exists():
        return []
    return sorted(directory.glob(f"*.{split}.jsonl"))


def load_gold(split: str) -> list[dict]:
    rows = []
    for path in gold_paths(split):
        rows.extend(read_jsonl(path))
    return rows


def load_lobes() -> dict[str, str]:
    path = BENCH / "region_lobes.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def prf(gold: set, pred: set) -> dict | None:
    if not gold and not pred:
        return None
    true_pos = len(gold & pred)
    false_pos = len(pred - gold)
    false_neg = len(gold - pred)
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": true_pos,
        "fp": false_pos,
        "fn": false_neg,
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def region_names(target: dict) -> set[str]:
    names = set()
    for region in target.get("regions") or []:
        if isinstance(region, str):
            if region:
                names.add(region)
            continue
        if not isinstance(region, dict):
            continue
        count = region.get("count", 1)
        try:
            positive = float(count) > 0
        except (TypeError, ValueError):
            positive = False
        column = region.get("column") or ""
        if positive and column:
            names.add(column)
    return names


def item_text(item: dict) -> str:
    return " ".join(str(item.get("text") or "").split())


def diagnosis_sets(target: dict) -> dict[str, set[str]]:
    diagnosis = set()
    seizure_type = set()
    for item in target.get("diagnosis") or []:
        if not isinstance(item, dict):
            continue
        text = item_text(item)
        category = str(item.get("DiagCategory") or "")
        negation = str(item.get("Negation") or "")
        if category in SEIZURE_CATEGORIES:
            seizure_type.add(f"{text}|{category}|{negation}")
        else:
            diagnosis.add(f"{text}|{negation}")
    for item in target.get("seizure_type") or []:
        if isinstance(item, dict):
            text = item_text(item)
            category = str(item.get("DiagCategory") or "")
            negation = str(item.get("Negation") or "")
            seizure_type.add(f"{text}|{category}|{negation}")
    cause = set()
    for item in target.get("cause") or []:
        if isinstance(item, dict):
            cause.add(f"{item_text(item)}|{item.get('Negation') or ''}")
    return {"diagnosis": diagnosis, "seizure_type": seizure_type, "cause": cause}


def investigation_set(target: dict) -> set[str]:
    found = set()
    for item in target.get("investigation") or []:
        if not isinstance(item, dict):
            continue
        extras = []
        for key in sorted(item):
            if key in {"text", "Certainty", "CUI", "CUIPhrase"}:
                continue
            extras.append(f"{key}={item[key]}")
        found.add(item_text(item) + "|" + ",".join(extras))
    return found


def drug_set(target: dict) -> set[str]:
    found = set()
    for item in target.get("drug") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("DrugName") or item_text(item))
        dose = str(item.get("DrugDose") or "")
        unit = str(item.get("DoseUnit") or "")
        frequency = str(item.get("Frequency") or "")
        found.add("|".join((name, dose, unit, frequency)))
    return found


def frequency_set(target: dict) -> set[str]:
    found = set()
    skip = {"text", "Certainty", "CUI", "CUIPhrase"}
    for item in target.get("frequency") or []:
        if not isinstance(item, dict):
            continue
        parts = [item_text(item)]
        for key in sorted(item):
            if key in skip:
                continue
            parts.append(f"{key}={item[key]}")
        found.add("|".join(parts))
    return found


def parent_ids(target: dict) -> set[str]:
    found = set()
    for parent in target.get("parents") or []:
        if isinstance(parent, dict):
            parent_id = parent.get("parent_id") or ""
        else:
            parent_id = str(parent)
        if parent_id:
            found.add(parent_id)
    return found


def synonym_strings(target: dict) -> set[str]:
    found = set()
    for item in target.get("synonyms") or []:
        if isinstance(item, dict):
            text = item.get("synonym") or ""
        else:
            text = str(item)
        if text:
            found.add(text)
    return found


def index_predictions(rows: list[dict]) -> dict[tuple[str, str], dict]:
    found = {}
    for row in rows:
        found[(row.get("task", ""), row.get("source_id", ""))] = row.get("target") or {}
    return found


def score_semiology(gold_rows: list[dict], preds: dict[tuple[str, str], dict], lobe_of: dict[str, str]) -> dict:
    example_f1 = []
    unsupported = 0
    lobe_counts: dict[str, dict[str, int]] = {}
    for row in gold_rows:
        key = (row["task"], row["source_id"])
        gold = region_names(row["target"])
        pred = region_names(preds.get(key, {}))
        stats = prf(gold, pred)
        if stats is None:
            continue
        example_f1.append(stats["f1"])
        unsupported += stats["fp"]
        gold_lobes = {lobe_of[name] for name in gold if name in lobe_of}
        pred_lobes = {lobe_of[name] for name in pred if name in lobe_of}
        for lobe in gold_lobes | pred_lobes:
            cell = lobe_counts.setdefault(lobe, {"tp": 0, "fp": 0, "fn": 0})
            if lobe in gold_lobes and lobe in pred_lobes:
                cell["tp"] += 1
            elif lobe in pred_lobes:
                cell["fp"] += 1
            else:
                cell["fn"] += 1
    lobe_f1 = []
    for _lobe, cell in sorted(lobe_counts.items()):
        if cell["tp"] + cell["fn"] == 0:
            continue
        precision = cell["tp"] / (cell["tp"] + cell["fp"]) if cell["tp"] + cell["fp"] else 0.0
        recall = cell["tp"] / (cell["tp"] + cell["fn"]) if cell["tp"] + cell["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lobe_f1.append(f1)
    return {
        "task": "semiology_localization",
        "examples": len(example_f1),
        "set_f1": mean(example_f1),
        "lobe_macro_f1": mean(lobe_f1),
        "lobes_scored": len(lobe_f1),
        "unsupported_regions": unsupported,
    }


def merge_targets(rows: list[dict]) -> dict:
    merged: dict = {}
    for row in rows:
        for key, value in (row.get("target") or {}).items():
            if isinstance(value, list):
                merged.setdefault(key, []).extend(value)
            else:
                merged.setdefault(key, value)
    return merged


def swansea_field_sets(target: dict) -> dict[str, set[str]]:
    fields = diagnosis_sets(target)
    fields["investigation"] = investigation_set(target)
    fields["drug"] = drug_set(target)
    fields["frequency"] = frequency_set(target)
    return fields


def score_swansea(gold_rows: list[dict], preds: dict[tuple[str, str], dict]) -> dict:
    by_letter: dict[str, list[dict]] = {}
    for row in gold_rows:
        by_letter.setdefault(row["source_id"], []).append(row)
    letter_f1 = []
    field_f1: dict[str, list[float]] = {}
    unsupported = 0
    for letter, rows in sorted(by_letter.items()):
        gold_target = merge_targets(rows)
        pred_parts = []
        for row in rows:
            pred_parts.append({"target": preds.get((row["task"], row["source_id"]), {})})
        pred_target = merge_targets(pred_parts)
        gold_fields = swansea_field_sets(gold_target)
        pred_fields = swansea_field_sets(pred_target)
        scores = []
        for name, gold in gold_fields.items():
            if not gold:
                continue
            stats = prf(gold, pred_fields.get(name) or set())
            if stats is None:
                continue
            scores.append(stats["f1"])
            field_f1.setdefault(name, []).append(stats["f1"])
            unsupported += stats["fp"]
        if scores:
            letter_f1.append(sum(scores) / len(scores))
    return {
        "task": "swansea",
        "letters": len(letter_f1),
        "field_f1": mean(letter_f1),
        "by_field": {name: mean(values) for name, values in sorted(field_f1.items())},
        "unsupported_fields": unsupported,
    }


def score_ontology(gold_rows: list[dict], preds: dict[tuple[str, str], dict], task: str, extract) -> dict:
    values = []
    unsupported = 0
    for row in gold_rows:
        if row["task"] != task:
            continue
        stats = prf(extract(row["target"]), extract(preds.get((row["task"], row["source_id"]), {})))
        if stats is None:
            continue
        values.append(stats["f1"])
        unsupported += stats["fp"]
    return {
        "task": task,
        "examples": len(values),
        "set_f1": mean(values),
        "unsupported": unsupported,
    }


def score_split(gold_rows: list[dict], pred_rows: list[dict] | None, lobe_of: dict[str, str]) -> dict:
    preds = index_predictions(gold_rows if pred_rows is None else pred_rows)
    semio = [row for row in gold_rows if row["task"] == "semiology_localization"]
    swan = [row for row in gold_rows if row["task"] in SWANSEA_TASKS]
    report = {
        "semiology": score_semiology(semio, preds, lobe_of),
        "swansea": score_swansea(swan, preds),
        "ontology_parent": score_ontology(gold_rows, preds, "ontology_parent", parent_ids),
        "ontology_synonym": score_ontology(gold_rows, preds, "ontology_synonym", synonym_strings),
    }
    return report


def format_report(split: str, report: dict, gold_check: bool) -> str:
    lines = [f"split: {split}", f"mode: {'gold against gold' if gold_check else 'predictions'}"]
    semio = report["semiology"]
    lines.append(
        "semiology set F1: "
        + _fmt(semio["set_f1"])
        + f" on {semio['examples']} rows; lobe macro F1: "
        + _fmt(semio["lobe_macro_f1"])
        + f" over {semio['lobes_scored']} lobes; unsupported regions: {semio['unsupported_regions']}"
    )
    swan = report["swansea"]
    lines.append(
        "swansea field F1: "
        + _fmt(swan["field_f1"])
        + f" on {swan['letters']} letters; unsupported field values: {swan['unsupported_fields']}"
    )
    for name, value in swan["by_field"].items():
        lines.append(f"  {name}: {_fmt(value)}")
    for key in ("ontology_parent", "ontology_synonym"):
        block = report[key]
        lines.append(
            f"{key} set F1: {_fmt(block['set_f1'])} on {block['examples']} rows; "
            f"unsupported: {block['unsupported']}"
        )
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def expect_perfect(report: dict) -> None:
    checks = [
        report["semiology"]["set_f1"],
        report["semiology"]["lobe_macro_f1"],
        report["swansea"]["field_f1"],
        report["ontology_parent"]["set_f1"],
        report["ontology_synonym"]["set_f1"],
    ]
    if any(value is None or abs(value - 1.0) > 1e-9 for value in checks):
        raise SystemExit("gold-against-gold score was not 1. The scorer and the rows disagree.")
    if report["semiology"]["unsupported_regions"] or report["swansea"]["unsupported_fields"]:
        raise SystemExit("gold-against-gold reported unsupported predictions")


def self_test() -> None:
    stats = prf({"temporal_lobe", "hippocampus"}, {"temporal_lobe", "frontal_lobe"})
    if stats is None or abs(stats["f1"] - 0.5) > 1e-9 or stats["fp"] != 1:
        raise SystemExit(f"set F1 example failed: {stats}")
    parents = prf({"HP:0001250"}, {"HP:0001250"})
    if parents is None or parents["f1"] != 1.0:
        raise SystemExit("parent id example failed")
    wrong_label = parent_ids(
        {"parents": [{"parent_id": "HP:1", "parent_label": "seizure"}]}
    )
    other = parent_ids({"parents": [{"parent_id": "HP:2", "parent_label": "seizure"}]})
    mismatch = prf(wrong_label, other)
    if mismatch is None or mismatch["f1"] != 0.0:
        raise SystemExit("a matching parent label was given credit for a wrong id")


def main() -> int:
    parser = argparse.ArgumentParser(description="Score SESLM v2 with the declared metrics")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--predictions", type=Path, help="JSONL with task, source_id, and target")
    parser.add_argument("--check-gold", action="store_true", help="Score the gold rows against themselves")
    parser.add_argument("--self-test", action="store_true", help="Check the documented set-F1 example")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("self-test: set F1 example is 0.5; parent-label text is not credit")
        if not args.check_gold and args.predictions is None:
            return 0
    if args.check_gold and args.predictions is not None:
        print("Pass either --check-gold or --predictions.", file=sys.stderr)
        return 2
    if not args.check_gold and args.predictions is None:
        print("Pass --check-gold, --predictions, or --self-test.", file=sys.stderr)
        return 2
    gold = load_gold(args.split)
    if not gold:
        print(f"No v2 {args.split} rows. Run python3 src/prepare_v2.py first.", file=sys.stderr)
        return 1
    preds = None if args.check_gold else read_jsonl(args.predictions)
    report = score_split(gold, preds, load_lobes())
    sys.stdout.write(format_report(args.split, report, args.check_gold))
    if args.check_gold:
        expect_perfect(report)
    elif args.split == "test":
        print("This call scores the v2 test hash. The plan scores each test hash once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
