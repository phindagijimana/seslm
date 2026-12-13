#!/usr/bin/env python3
"""Build the v2 instruction rows and the v2 bench from files already on disk.

Writes data/epi_instruct_v2/ and data/epi_bench/layer_a_v2/. Does not edit
data/epi_bench/layer_a/ or data/epi_instruct/. Refuses to run when the v1
hash does not match. SZFreqExtract is skipped until data/licenses/LOG.md has
a row that allows training on it.

    python3 src/prepare_v2.py
    python3 src/prepare_v2.py --force
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_layer_a as layer_a
import score_v2

ROOT = layer_a.ROOT
SEED = layer_a.SEED
SPLITS = ("train", "dev", "test")
V2_BENCH = ROOT / "data" / "epi_bench" / "layer_a_v2"
V2_INSTRUCT = ROOT / "data" / "epi_instruct_v2"
V1_HASH = layer_a.LAYER_A / "HASHES.txt"
LICENSE_LOG = ROOT / "data" / "licenses" / "LOG.md"
SWANSEA = ROOT / "data" / "swansea" / "Gold1-200_corrected_spelling"
STATUS_PATH = ROOT / "src" / "V2_STATUS.md"

ONTOLOGY_TASKS = ("ontology_parent", "ontology_synonym")
SWANSEA_TASKS = (
    "swansea_diagnosis",
    "swansea_investigation",
    "swansea_prescription",
    "swansea_frequency",
)
SKIP_ATTR = {"CUI", "CUIPhrase"}
KEEP_INVESTIGATION = (
    "MRI_Performed",
    "MRI_Results",
    "EEG_Performed",
    "EEG_Results",
    "EEG_Type",
    "CT_Performed",
    "CT_Results",
)
KEEP_FREQUENCY = (
    "NumberOfSeizures",
    "LowerNumberOfSeizures",
    "UpperNumberOfSeizures",
    "TimePeriod",
    "NumberOfTimePeriods",
    "LowerNumberOfTimePeriods",
    "UpperNumberOfTimePeriods",
    "FrequencyChange",
    "Negation",
)


def v1_hash_ok() -> tuple[bool, str]:
    if not V1_HASH.exists():
        return False, "v1 HASHES.txt is missing"
    lines = []
    for line in V1_HASH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            lines.append(line)
    if len(lines) != 3:
        return False, f"v1 HASHES.txt has {len(lines)} lines"
    for line in lines:
        digest, name = line.split()
        path = layer_a.LAYER_A / name
        if not path.exists():
            return False, f"missing {path}"
        actual = layer_a.sha256_file(path)
        if actual != digest:
            return False, f"v1 hash mismatch for {name}"
    return True, "v1 hash matches"


def szfreq_training_allowed() -> bool:
    if not LICENSE_LOG.exists():
        return False
    for line in LICENSE_LOG.read_text(encoding="utf-8").splitlines():
        lower = line.lower()
        if "szfreq" not in lower and "rashmie/szfreqextract" not in lower:
            continue
        cells = [cell.strip().lower() for cell in line.strip().strip("|").split("|")]
        if any(cell == "yes" or cell.startswith("yes,") or cell.startswith("yes ") for cell in cells):
            return True
    return False


def v2_outputs() -> list[Path]:
    paths = []
    for task in ("semiology_localization",) + ONTOLOGY_TASKS + SWANSEA_TASKS:
        paths.append(V2_BENCH / f"{task}.test.jsonl")
        paths.append(V2_INSTRUCT / f"{task}.train.jsonl")
        paths.append(V2_INSTRUCT / f"{task}.dev.jsonl")
    paths.extend(
        [
            V2_BENCH / "HASHES.txt",
            V2_BENCH / "LEAKAGE_CHECK.txt",
            V2_BENCH / "region_lobes.json",
            V2_BENCH / "LETTER_SPLITS.txt",
            V2_INSTRUCT / "SZFREQ_STATUS.txt",
            STATUS_PATH,
        ]
    )
    return paths


def clear_v2() -> None:
    for path in v2_outputs():
        if path.exists():
            path.unlink()


def parse_ann(ann_text: str, letter: str) -> tuple[list[dict], int]:
    entities: dict[str, dict] = {}
    order: list[str] = []
    attributes: dict[str, dict[str, str]] = defaultdict(dict)
    mismatches = 0
    for line in ann_text.splitlines():
        if not line or line[0] not in {"T", "A"}:
            continue
        if line.startswith("T"):
            try:
                ent_id, field, _ann_text = line.split("\t", 2)
            except ValueError:
                mismatches += 1
                continue
            bits = field.replace(";", " ").split()
            if len(bits) < 3 or (len(bits) - 1) % 2 != 0:
                mismatches += 1
                continue
            etype = bits[0]
            numbers = [int(bit) for bit in bits[1:]]
            pieces = []
            for start, end in zip(numbers[0::2], numbers[1::2]):
                piece = letter[start:end]
                if not piece:
                    mismatches += 1
                pieces.append(piece)
            text = layer_a.norm_ws(" ".join(pieces))
            entities[ent_id] = {"id": ent_id, "type": etype, "start": numbers[0], "text": text}
            order.append(ent_id)
        else:
            try:
                _attr_id, rest = line.split("\t", 1)
            except ValueError:
                mismatches += 1
                continue
            parts = rest.replace("\t", " ").split(" ", 2)
            if len(parts) < 3:
                mismatches += 1
                continue
            name, ent_id, value = parts
            if name in SKIP_ATTR:
                continue
            attributes[ent_id][name] = value
    rows = []
    for ent_id in order:
        entity = entities[ent_id]
        entity["attributes"] = dict(attributes.get(ent_id, {}))
        rows.append(entity)
    return rows, mismatches


def record(text: str, attributes: dict[str, str], keep: tuple[str, ...] | None) -> dict:
    item = {"text": text}
    names = keep if keep is not None else tuple(sorted(attributes))
    for name in names:
        if name in attributes and name not in SKIP_ATTR:
            item[name] = attributes[name]
    return item


def swansea_targets(entities: list[dict]) -> dict[str, dict]:
    diagnosis = []
    seizure_type = []
    cause = []
    investigation = []
    drug = []
    frequency = []
    for entity in entities:
        attrs = entity["attributes"]
        kind = entity["type"]
        if kind == "Diagnosis":
            item = record(entity["text"], attrs, ("DiagCategory", "Negation", "Certainty"))
            category = attrs.get("DiagCategory", "")
            if category in score_v2.SEIZURE_CATEGORIES:
                seizure_type.append(item)
            else:
                diagnosis.append(item)
        elif kind == "EpilepsyCause":
            cause.append(record(entity["text"], attrs, ("Negation", "Certainty")))
        elif kind == "Investigations":
            investigation.append(record(entity["text"], attrs, KEEP_INVESTIGATION))
        elif kind == "Prescription":
            drug.append(record(entity["text"], attrs, ("DrugName", "DrugDose", "DoseUnit", "Frequency")))
        elif kind == "SeizureFrequency":
            frequency.append(record(entity["text"], attrs, KEEP_FREQUENCY))
    targets = {}
    if diagnosis or seizure_type or cause:
        targets["swansea_diagnosis"] = {
            "diagnosis": diagnosis,
            "seizure_type": seizure_type,
            "cause": cause,
        }
    if investigation:
        targets["swansea_investigation"] = {"investigation": investigation}
    if drug:
        targets["swansea_prescription"] = {"drug": drug}
    if frequency:
        targets["swansea_frequency"] = {"frequency": frequency}
    return targets


def stratum_of(targets: dict[str, dict]) -> str:
    flags = []
    diagnosis = targets.get("swansea_diagnosis") or {}
    if diagnosis.get("diagnosis"):
        flags.append("diagnosis")
    if diagnosis.get("seizure_type"):
        flags.append("seizure_type")
    if diagnosis.get("cause"):
        flags.append("cause")
    if "swansea_investigation" in targets:
        flags.append("investigation")
    if "swansea_prescription" in targets:
        flags.append("drug")
    if "swansea_frequency" in targets:
        flags.append("frequency")
    return "+".join(flags) if flags else "no_scored_field"


def split_counts(size: int) -> dict[str, int]:
    if size <= 0:
        return {"train": 0, "dev": 0, "test": 0}
    if size == 1:
        return {"train": 1, "dev": 0, "test": 0}
    if size == 2:
        return {"train": 1, "dev": 1, "test": 0}
    n_test = max(1, int(round(size * 0.15)))
    n_dev = max(1, int(round(size * 0.15)))
    while size - n_dev - n_test < 1:
        if n_test >= n_dev and n_test > 1:
            n_test -= 1
        elif n_dev > 1:
            n_dev -= 1
        else:
            break
    return {"train": size - n_dev - n_test, "dev": n_dev, "test": n_test}


def assign_letters(letters: list[dict]) -> dict[str, str]:
    rng = random.Random(SEED)
    groups: dict[str, list[dict]] = defaultdict(list)
    for letter in letters:
        groups[letter["stratum"]].append(letter)
    assigned = {}
    for stratum in sorted(groups):
        items = list(groups[stratum])
        rng.shuffle(items)
        counts = split_counts(len(items))
        cursor = 0
        for split in SPLITS:
            for letter in items[cursor : cursor + counts[split]]:
                assigned[letter["letter_id"]] = split
            cursor += counts[split]
    return assigned


def load_swansea() -> tuple[dict[str, dict[str, list[dict]]], dict[str, str], dict]:
    if not SWANSEA.is_dir():
        raise RuntimeError(f"missing {SWANSEA}. Download the Swansea zip before building v2.")
    letters = []
    mismatches = 0
    for path in sorted(SWANSEA.glob("EA*.txt")):
        letter_id = path.stem
        ann_path = path.with_suffix(".ann")
        if not ann_path.exists():
            raise RuntimeError(f"{letter_id} has no .ann file")
        letter = path.read_text(encoding="utf-8")
        entities, missed = parse_ann(ann_path.read_text(encoding="utf-8"), letter)
        mismatches += missed
        targets = swansea_targets(entities)
        letters.append(
            {
                "letter_id": letter_id,
                "text": letter,
                "stratum": stratum_of(targets),
                "targets": targets,
            }
        )
    if len(letters) != 200:
        raise RuntimeError(f"expected 200 Swansea letters, found {len(letters)}")
    assigned = assign_letters(letters)
    rows: dict[str, dict[str, list[dict]]] = {
        task: {split: [] for split in SPLITS} for task in SWANSEA_TASKS
    }
    for letter in letters:
        split = assigned[letter["letter_id"]]
        for task, target in letter["targets"].items():
            rows[task][split].append(
                {
                    "task": task,
                    "source": "swansea",
                    "source_id": letter["letter_id"],
                    "input": (
                        "Extract the annotated fields from this synthetic epilepsy clinic letter.\n"
                        f"letter_id: {letter['letter_id']}\n\n"
                        f"{letter['text'].rstrip()}\n"
                    ),
                    "target": target,
                    "split": split,
                }
            )
    for task in rows:
        for split in SPLITS:
            rows[task][split].sort(key=lambda row: row["source_id"])
    meta = {
        "letters": len(letters),
        "letters_with_scored_fields": sum(1 for letter in letters if letter["targets"]),
        "span_mismatches": mismatches,
        "by_split": {split: sum(1 for value in assigned.values() if value == split) for split in SPLITS},
        "rows": {task: {split: len(rows[task][split]) for split in SPLITS} for task in SWANSEA_TASKS},
    }
    return rows, assigned, meta


def region_lobe_map() -> dict[str, str]:
    path = layer_a.find_semio_xlsx()
    if path is None:
        raise RuntimeError("Semio2Brain workbook is missing")
    rows, _names = layer_a.read_xlsx_sheet(path, "Main")
    header_row = None
    for number in sorted(rows):
        values = {layer_a.norm_ws(value) for value in rows[number].values() if layer_a.norm_ws(value)}
        if "Reported Semiology" in values and "Reference" in values and "TL" in values:
            header_row = number
            break
    if header_row is None:
        raise RuntimeError("Semio2Brain header row was not found")
    header = {
        index: layer_a.norm_ws(value)
        for index, value in rows[header_row].items()
        if layer_a.norm_ws(value)
    }
    mapping = {}
    current = None
    for index in sorted(header):
        name = header[index]
        if name == "TL":
            current = name
        if current is None:
            continue
        if name in layer_a.TOP_LEVEL_SET:
            current = name
        mapping[name] = current
        if name == "Perisylvian":
            break
    if not mapping or "TL" not in mapping:
        raise RuntimeError("region-to-lobe map is empty")
    return mapping


def select_ontology_v2(pools: layer_a.OntologyPools) -> tuple[dict, dict[str, int]]:
    rng = random.Random(SEED)
    native = []
    for concept in pools.both["epio"] + pools.syn_only["epio"]:
        if "fraunhofer.de" in concept.source_id:
            native.append(concept)
    if not native:
        raise RuntimeError("no native EPIO synonym concepts were found")
    rng.shuffle(native)
    counts = split_counts(len(native))
    placement = {}
    cursor = 0
    for split in SPLITS:
        for concept in native[cursor : cursor + counts[split]]:
            placement[concept.source_id] = split
        cursor += counts[split]
    if any(split not in placement.values() for split in SPLITS):
        raise RuntimeError("native EPIO synonyms were not placed in every split")

    rows = {task: {split: [] for split in SPLITS} for task in ONTOLOGY_TASKS}
    used = {split: 0 for split in SPLITS}

    def add(concept: layer_a.Concept, split: str, include_parent: bool, include_syn: bool) -> None:
        if include_parent and concept.parents:
            rows["ontology_parent"][split].append(layer_a.make_parent_row(concept, split))
            used[split] += 1
        if include_syn and concept.synonyms:
            rows["ontology_synonym"][split].append(layer_a.make_synonym_row(concept, split))
            used[split] += 1

    for concept in native:
        add(concept, placement[concept.source_id], bool(concept.parents), bool(concept.synonyms))

    queues = {}
    for source in ("epio", "hpo"):
        queue = layer_a.concept_priority_queue(source, pools, rng)
        queues[source] = [item for item in queue if item[0].source_id not in placement]
    def take_one(queue: list, room: int):
        for index, item in enumerate(queue):
            cost = int(item[1]) + int(item[2])
            if 0 < cost <= room:
                return queue.pop(index)
        return None

    prefer_epio = True
    stall = 0
    order = ["train", "dev", "test"]
    index = 0
    while stall < len(order):
        split = order[index % len(order)]
        index += 1
        room = layer_a.ONTOLOGY_CAP[split] - used[split]
        if room <= 0:
            stall += 1
            continue
        first, second = ("epio", "hpo") if prefer_epio else ("hpo", "epio")
        taken = take_one(queues[first], room)
        if taken is None:
            taken = take_one(queues[second], room)
        if taken is None:
            stall += 1
            continue
        prefer_epio = not prefer_epio
        stall = 0
        add(taken[0], split, taken[1], taken[2])

    native_syn_rows = {split: 0 for split in SPLITS}
    for split in SPLITS:
        for row in rows["ontology_synonym"][split]:
            if row["source"] == "epio" and "fraunhofer.de" in row["source_id"]:
                native_syn_rows[split] += 1
        if native_syn_rows[split] == 0:
            raise RuntimeError(f"v2 {split} has no native EPIO synonym row")
        for task in ONTOLOGY_TASKS:
            rows[task][split].sort(key=lambda row: (row["source"], row["source_id"]))
            if len(rows["ontology_parent"][split]) + len(rows["ontology_synonym"][split]) > layer_a.ONTOLOGY_CAP[split]:
                raise RuntimeError(f"ontology {split} exceeded its cap")
    return rows, native_syn_rows


def leakage_v2(rows: list[dict], letters: dict[str, str]) -> tuple[bool, str]:
    splits_for_unit: dict[tuple[str, str], set[str]] = defaultdict(set)
    articles: dict[str, set[str]] = defaultdict(set)
    by_split = defaultdict(int)
    for row in rows:
        splits_for_unit[(row["source"], row["source_id"])].add(row["split"])
        by_split[row["split"]] += 1
        article = layer_a.article_from_source_id(row["source"], row["source_id"])
        if article:
            articles[article].add(row["split"])
    leaked_units = sorted(
        f"{source}:{source_id}"
        for (source, source_id), splits in splits_for_unit.items()
        if len(splits) > 1
    )
    leaked_articles = sorted(article for article, splits in articles.items() if len(splits) > 1)
    letter_vs_rows = []
    for row in rows:
        if row["source"] == "swansea" and letters.get(row["source_id"]) != row["split"]:
            letter_vs_rows.append(row["source_id"])
    passed = not leaked_units and not leaked_articles and not letter_vs_rows
    lines = [
        f"result: {'PASS' if passed else 'FAIL'}",
        f"rows_checked: {len(rows)}",
        f"units_checked: {len(splits_for_unit)}",
        f"units_in_more_than_one_split: {len(leaked_units)}",
        f"semio2brain_articles_checked: {len(articles)}",
        f"semio2brain_articles_in_more_than_one_split: {len(leaked_articles)}",
        f"swansea_letters: {len(letters)}",
        "rows_by_split:",
    ]
    for split in SPLITS:
        lines.append(f"  {split}: {by_split[split]}")
    if leaked_units:
        lines.append("leaked_units:")
        lines.extend(f"  {unit}" for unit in leaked_units[:20])
    if leaked_articles:
        lines.append("leaked_articles:")
        lines.extend(f"  {article[:180]}" for article in leaked_articles[:20])
    if passed:
        lines.append("No source unit appears in more than one split.")
        lines.append("No Semio2Brain article appears in more than one split.")
        lines.append("Every Swansea row uses the letter split.")
    return passed, "\n".join(lines) + "\n"


def all_rows(bundle: dict) -> list[dict]:
    rows = []
    for by_split in bundle.values():
        for split in SPLITS:
            rows.extend(by_split[split])
    return rows


def write_bundle(bundle: dict) -> None:
    V2_BENCH.mkdir(parents=True, exist_ok=True)
    V2_INSTRUCT.mkdir(parents=True, exist_ok=True)
    for task, by_split in bundle.items():
        for split, rows in by_split.items():
            directory = V2_BENCH if split == "test" else V2_INSTRUCT
            layer_a.write_jsonl(directory / f"{task}.{split}.jsonl", rows)


def write_hashes() -> None:
    lines = []
    for path in sorted(V2_BENCH.glob("*.test.jsonl")):
        lines.append(f"{layer_a.sha256_file(path)}  {path.name}")
    (V2_BENCH / "HASHES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_status(
    counts: dict[str, dict[str, int]],
    native_syn: dict[str, int],
    swan_meta: dict,
    letters: dict[str, str],
    szfreq: str,
) -> str:
    lines = [
        "# v2 build status",
        "",
        "Generated by `src/prepare_v2.py`. v1 `data/epi_bench/layer_a/HASHES.txt` was checked before and after this build and was not rewritten.",
        "",
        f"Seed: {SEED}.",
        "",
        "## Counts",
        "",
        "| task | train | dev | test |",
        "|---|---:|---:|---:|",
    ]
    for task in ("semiology_localization", *ONTOLOGY_TASKS, *SWANSEA_TASKS):
        by_split = counts[task]
        lines.append(f"| {task} | {by_split['train']} | {by_split['dev']} | {by_split['test']} |")
    lines.extend(
        [
            "",
            "## Ontology",
            "",
            "Native EPIO synonym rows, the count that was 0 in v1 train:",
            "",
        ]
    )
    for split in SPLITS:
        lines.append(f"- {split}: {native_syn[split]}")
    lines.extend(
        [
            "",
            "## Swansea letters",
            "",
            f"Letters: {swan_meta['letters']}. Letters with at least one scored field: {swan_meta['letters_with_scored_fields']}. Span mismatches: {swan_meta['span_mismatches']}.",
            "",
            "| split | letters |",
            "|---|---:|",
        ]
    )
    for split in SPLITS:
        lines.append(f"| {split} | {sum(1 for value in letters.values() if value == split)} |")
    lines.extend(["", "Instruction rows:", ""])
    for task, by_split in swan_meta["rows"].items():
        lines.append(
            f"- {task}: train {by_split['train']}, dev {by_split['dev']}, test {by_split['test']}"
        )
    lines.extend(
        [
            "",
            "Onset, WhenDiagnosed, PatientHistory, and BirthHistory spans stay in the `.ann` files. They are not instruction rows. The declared score does not include them.",
            "",
            "## SZFreqExtract",
            "",
            szfreq,
            "",
            "## Still required before QLoRA",
            "",
            "A GPU, the Phase 3 table on this v2 hash, and the 1.7B dev choice between learning rates 1e-4 and 2e-4. Rank 16 and alpha 32 stay fixed. This script does not train.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare SESLM v2 rows without touching v1")
    parser.add_argument("--force", action="store_true", help="Rebuild v2 even if its HASHES.txt exists")
    args = parser.parse_args()
    ok, message = v1_hash_ok()
    if not ok:
        print(message, file=sys.stderr)
        return 1
    if (V2_BENCH / "HASHES.txt").exists() and not args.force:
        print(
            "Refusing to overwrite v2 because data/epi_bench/layer_a_v2/HASHES.txt exists. Pass --force to rebuild v2.",
            file=sys.stderr,
        )
        return 2
    if args.force:
        clear_v2()

    semio_bundle, semio_notes, _semio_meta = layer_a.load_semiology()
    semio = semio_bundle.get("semiology_localization") or {}
    if not semio or not any(semio.get(split) for split in SPLITS):
        print("\n".join(semio_notes), file=sys.stderr)
        print("Semiology rows were not built. v2 was not written.", file=sys.stderr)
        return 1
    lobes = region_lobe_map()

    pools, pool_note = layer_a.build_ontology_pools()
    if pools is None:
        print(pool_note or "ontology pools were not built", file=sys.stderr)
        return 1
    ontology, native_syn = select_ontology_v2(pools)

    swan_rows, letters, swan_meta = load_swansea()
    if swan_meta["span_mismatches"]:
        print(f"Swansea span mismatches: {swan_meta['span_mismatches']}", file=sys.stderr)
        if swan_meta["span_mismatches"] > 20:
            print("Too many span mismatches. v2 was not written.", file=sys.stderr)
            return 1

    bundle = {}
    bundle.update(semio_bundle)
    bundle.update(ontology)
    bundle.update(swan_rows)
    rows = all_rows(bundle)
    layer_a.validate_rows(rows)
    passed, leakage = leakage_v2(rows, letters)
    if not passed:
        print(leakage, file=sys.stderr)
        print("Leakage check failed. v2 was not written.", file=sys.stderr)
        return 1
    report = score_v2.score_split(rows, None, lobes)
    # Gold check is per the whole build, not one split. Restricting the check
    # to each split catches a scorer that only looks perfect in aggregate.
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        score_v2.expect_perfect(score_v2.score_split(split_rows, None, lobes))

    if szfreq_training_allowed():
        szfreq = (
            "A license row allows SZFreqExtract training, and this builder does not read those files yet. "
            "Add the converter before using them."
        )
    else:
        szfreq = (
            "Not included. data/licenses/LOG.md has no row that allows training on SZFreqExtract. "
            "The data README does not name a license. Swansea frequency rows are included. Their test file is not a substitute for SZFreqExtract's published test."
        )

    write_bundle(bundle)
    (V2_BENCH / "LEAKAGE_CHECK.txt").write_text(leakage, encoding="utf-8")
    (V2_BENCH / "region_lobes.json").write_text(
        json.dumps(lobes, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    letter_lines = [f"{letter_id}\t{letters[letter_id]}" for letter_id in sorted(letters)]
    (V2_BENCH / "LETTER_SPLITS.txt").write_text("\n".join(letter_lines) + "\n", encoding="utf-8")
    (V2_INSTRUCT / "SZFREQ_STATUS.txt").write_text(szfreq + "\n", encoding="utf-8")
    write_hashes()
    counts = {
        task: {split: len(by_split[split]) for split in SPLITS}
        for task, by_split in bundle.items()
    }
    STATUS_PATH.write_text(
        render_status(counts, native_syn, swan_meta, letters, szfreq),
        encoding="utf-8",
    )
    ok_after, message_after = v1_hash_ok()
    if not ok_after:
        print(message_after, file=sys.stderr)
        return 1
    print(leakage)
    print(score_v2.format_report("all", report, True))
    print(f"v2 rows: {len(rows)}. v1 hash still matches. Status: {STATUS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
