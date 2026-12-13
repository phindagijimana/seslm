#!/usr/bin/env python3
"""Build SESLM Layer A from local public sources.

Reads only files already on disk. Does not download EpSO, model weights, or
anything else. Labels are copied from the source files. Nothing here is an
epileptologist review.

Layer A (data/epi_bench/layer_a/) receives the test split and is hashed.
Train and dev are written after that, under data/epi_instruct/.
If data/epi_bench/layer_a/HASHES.txt exists, the script exits unless --force.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261212

CERTAINTY = "source association, not a confirmed zone for a new patient"

ONTOLOGY_CAP = {"train": 2000, "dev": 200, "test": 200}
SEMIOLOGY_CAP = {"train": 2000, "dev": 200, "test": 300}
FREQUENCY_CAP = {"train": 3000, "dev": 300, "test": 300}
CLASSIFICATION_CAP = {"train": 1000, "dev": 150, "test": 200}
SPLIT_ORDER = ("test", "dev", "train")

LAYER_A = ROOT / "data" / "epi_bench" / "layer_a"
LAYER_B = ROOT / "data" / "epi_bench" / "layer_b"
INSTRUCT = ROOT / "data" / "epi_instruct"
STATUS_PATH = ROOT / "src" / "BUILD_STATUS.md"

TASKS = (
    "ontology_parent",
    "ontology_synonym",
    "semiology_localization",
    "seizure_frequency",
    "classification",
)

# Top-level Semio2Brain localization headers, in sheet order. A later column
# belongs to the nearest preceding name in this set. This is only used to
# keep an article in one split. It is not written as a new clinical label.
TOP_LEVEL_HEADERS = (
    "TL",
    "FL",
    "CING",
    "PL",
    "OL",
    "INSULA",
    "Hypothalamus",
    "Sub-Callosal Cortex",
    "Cerebellum",
    "FT",
    "TO",
    "TP",
    "FTP",
    "TPO Junction",
    "PO",
    "FP",
    "Perisylvian",
)
TOP_LEVEL_SET = set(TOP_LEVEL_HEADERS)

OWL = "http://www.w3.org/2002/07/owl#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
XML = "http://www.w3.org/XML/1998/namespace"
SSML = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

OBO_IRI = re.compile(
    r"^https?://purl\.obolibrary\.org/obo/([A-Za-z0-9]+)_([A-Za-z0-9]+)$"
)
CJK = re.compile(r"[\u4e00-\u9fff]")


def norm_ws(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def local_name(tag: str | None) -> str:
    if not tag:
        return ""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def canon_id(iri_or_id: str) -> str:
    text = (iri_or_id or "").strip()
    match = OBO_IRI.match(text)
    if match:
        return f"{match.group(1)}:{match.group(2)}"
    return text


def is_trivial_parent(iri: str) -> bool:
    return iri.rstrip("/").endswith("#Thing") or iri.rstrip("/").endswith("/Thing")


def choose_label(pairs: list[tuple[str | None, str]]) -> str:
    cleaned: list[tuple[str | None, str]] = []
    for lang, text in pairs:
        collapsed = norm_ws(text)
        if collapsed:
            cleaned.append((lang, collapsed))
    for lang, text in cleaned:
        if lang and lang.lower().startswith("en"):
            return text
    for _lang, text in cleaned:
        if not CJK.search(text):
            return text
    if cleaned:
        return cleaned[0][1]
    return ""


def dump_row(row: dict) -> str:
    ordered = {
        "task": row["task"],
        "source": row["source"],
        "source_id": row["source_id"],
        "input": row["input"],
        "target": row["target"],
        "split": row["split"],
    }
    return json.dumps(ordered, ensure_ascii=False)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(dump_row(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_paths() -> list[Path]:
    paths = []
    for task in TASKS:
        paths.append(LAYER_A / f"{task}.test.jsonl")
        paths.append(INSTRUCT / f"{task}.train.jsonl")
        paths.append(INSTRUCT / f"{task}.dev.jsonl")
    paths.append(LAYER_A / "LEAKAGE_CHECK.txt")
    paths.append(LAYER_A / "HASHES.txt")
    return paths


def clear_outputs() -> None:
    for path in output_paths():
        if path.exists():
            path.unlink()


@dataclass
class Concept:
    source: str
    source_id: str
    label: str
    parents: list[dict] = field(default_factory=list)
    synonyms: list[dict] = field(default_factory=list)


@dataclass
class OntologyPools:
    both: dict[str, list[Concept]]
    parent_only: dict[str, list[Concept]]
    syn_only: dict[str, list[Concept]]
    versions: dict[str, str]
    parsed: dict[str, int]


def load_epio(path: Path) -> tuple[list[Concept], dict[str, str], str, int]:
    root = etree.parse(str(path)).getroot()
    version = ""
    for node in root.findall(f"{{{OWL}}}Ontology"):
        for child in node:
            if local_name(child.tag) == "versionIRI":
                version = child.get(f"{{{RDF}}}resource") or ""
    concepts: list[Concept] = []
    labels: dict[str, str] = {}
    seen: dict[str, Concept] = {}
    n_class = 0
    for node in root.findall(f"{{{OWL}}}Class"):
        about = node.get(f"{{{RDF}}}about") or ""
        if not about:
            continue
        n_class += 1
        label_pairs: list[tuple[str | None, str]] = []
        synonym_rows: list[tuple[str, str]] = []
        parent_iris: list[str] = []
        deprecated = False
        for child in node:
            name = local_name(child.tag)
            if name == "label" and child.text:
                label_pairs.append((child.get(f"{{{XML}}}lang"), child.text))
            elif name == "subClassOf":
                resource = child.get(f"{{{RDF}}}resource")
                if resource and not is_trivial_parent(resource):
                    parent_iris.append(resource)
            elif name.lower().endswith("synonym") and child.text and norm_ws(child.text):
                synonym_rows.append((name, norm_ws(child.text)))
            elif name.lower() == "deprecated" and norm_ws(child.text).lower() in {"true", "1"}:
                deprecated = True
        if deprecated:
            continue
        label = choose_label(label_pairs)
        source_id = canon_id(about)
        if not source_id or not label:
            continue
        parents = []
        seen_parents = set()
        for iri in parent_iris:
            parent_id = canon_id(iri)
            if not parent_id or parent_id == source_id or parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            parents.append({"parent_id": parent_id, "parent_label": None, "_raw": iri})
        synonyms = []
        seen_syn = set()
        for predicate, text in synonym_rows:
            key = (predicate, text.casefold())
            if key in seen_syn:
                continue
            seen_syn.add(key)
            synonyms.append({"synonym": text, "scope": predicate})
        concept = Concept(
            source="epio",
            source_id=source_id,
            label=label,
            parents=parents,
            synonyms=synonyms,
        )
        if source_id in seen:
            prior = seen[source_id]
            prior.parents.extend(concept.parents)
            prior.synonyms.extend(concept.synonyms)
            if len(label) > len(prior.label):
                prior.label = label
        else:
            seen[source_id] = concept
            concepts.append(concept)
        labels.setdefault(source_id, label)
    return concepts, labels, version, n_class


def parse_obo_quoted(rest: str) -> tuple[str | None, str]:
    if not rest.startswith('"'):
        return None, rest
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :].strip()
        chars.append(char)
        index += 1
    return None, rest


def load_hpo(path: Path) -> tuple[list[Concept], dict[str, str], str, int]:
    version = ""
    concepts: list[Concept] = []
    labels: dict[str, str] = {}
    current: dict | None = None
    n_term = 0

    def finish(stanza: dict | None) -> None:
        if not stanza or not stanza.get("id"):
            return
        if stanza["id"] in labels or stanza["obsolete"]:
            return
        label = norm_ws(stanza.get("name") or "")
        if not label:
            return
        concept = Concept(
            source="hpo",
            source_id=stanza["id"],
            label=label,
            parents=list(stanza["parents"]),
            synonyms=list(stanza["synonyms"]),
        )
        concepts.append(concept)
        labels[stanza["id"]] = label

    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n").rstrip("\r")
            if line.startswith("data-version:"):
                version = line.split(":", 1)[1].strip()
            if line == "[Term]":
                finish(current)
                n_term += 1
                current = {
                    "id": "",
                    "name": "",
                    "obsolete": False,
                    "parents": [],
                    "synonyms": [],
                    "_seen_syn": set(),
                    "_seen_parent": set(),
                }
                continue
            if line.startswith("[") and current is not None:
                finish(current)
                current = None
                continue
            if current is None or not line or line.startswith("!"):
                continue
            if line.startswith("id:"):
                current["id"] = norm_ws(line.split(":", 1)[1])
            elif line.startswith("name:"):
                current["name"] = line.split(":", 1)[1].strip()
            elif line.startswith("is_obsolete:") and "true" in line.lower():
                current["obsolete"] = True
            elif line.startswith("is_a:"):
                body = line.split(":", 1)[1].strip()
                parent_id = body.split()[0]
                comment = ""
                if "!" in body:
                    comment = norm_ws(body.split("!", 1)[1].split("{", 1)[0])
                if parent_id and parent_id not in current["_seen_parent"]:
                    current["_seen_parent"].add(parent_id)
                    current["parents"].append(
                        {"parent_id": parent_id, "parent_label": comment or None}
                    )
            elif line.startswith("synonym:"):
                text, tail = parse_obo_quoted(line.split(":", 1)[1].strip())
                if not text or not norm_ws(text):
                    continue
                if "obsolete_synonym" in tail:
                    continue
                scope = tail.split()[0] if tail else ""
                if not scope:
                    continue
                text = norm_ws(text)
                key = (scope, text.casefold())
                if key in current["_seen_syn"]:
                    continue
                current["_seen_syn"].add(key)
                current["synonyms"].append({"synonym": text, "scope": scope})
        finish(current)
    return concepts, labels, version, n_term


def resolve_parent_labels(concepts: list[Concept], labels: dict[str, str]) -> None:
    for concept in concepts:
        resolved = []
        seen = set()
        for parent in concept.parents:
            parent_id = parent["parent_id"]
            if not parent_id or parent_id in seen or parent_id == concept.source_id:
                continue
            seen.add(parent_id)
            label = labels.get(parent_id) or parent.get("parent_label")
            resolved.append({"parent_id": parent_id, "parent_label": label})
        resolved.sort(key=lambda item: item["parent_id"])
        concept.parents = resolved
        concept.synonyms = sorted(
            concept.synonyms, key=lambda item: (item["scope"], item["synonym"].casefold())
        )


def build_ontology_pools() -> tuple[OntologyPools | None, str]:
    epio_path = ROOT / "data" / "epio" / "epio.owl"
    hpo_path = ROOT / "data" / "ontologies" / "hp.obo"
    if not epio_path.exists():
        return None, "skipped: data/epio/epio.owl is missing"
    epio_concepts, epio_labels, epio_version, epio_n = load_epio(epio_path)
    hpo_concepts: list[Concept] = []
    hpo_labels: dict[str, str] = {}
    hpo_version = ""
    hpo_n = 0
    hpo_note = "data/ontologies/hp.obo was not present"
    if hpo_path.exists():
        hpo_concepts, hpo_labels, hpo_version, hpo_n = load_hpo(hpo_path)
        hpo_note = f"hp.obo data-version {hpo_version or 'unknown'} ({hpo_n} term stanzas)"
    labels = dict(hpo_labels)
    labels.update(epio_labels)
    resolve_parent_labels(epio_concepts, labels)
    resolve_parent_labels(hpo_concepts, labels)
    epio_ids = {concept.source_id for concept in epio_concepts}

    def bucket(concepts: list[Concept], skip_ids: set[str] | None = None) -> dict[str, list[Concept]]:
        both, parent_only, syn_only = [], [], []
        for concept in concepts:
            if skip_ids and concept.source_id in skip_ids:
                continue
            has_parent = bool(concept.parents)
            has_syn = bool(concept.synonyms)
            if has_parent and has_syn:
                both.append(concept)
            elif has_parent:
                parent_only.append(concept)
            elif has_syn:
                syn_only.append(concept)
        return {"both": both, "parent_only": parent_only, "syn_only": syn_only}

    epio_buckets = bucket(epio_concepts)
    hpo_buckets = bucket(hpo_concepts, skip_ids=epio_ids)
    pools = OntologyPools(
        both={"epio": epio_buckets["both"], "hpo": hpo_buckets["both"]},
        parent_only={"epio": epio_buckets["parent_only"], "hpo": hpo_buckets["parent_only"]},
        syn_only={"epio": epio_buckets["syn_only"], "hpo": hpo_buckets["syn_only"]},
        versions={
            "epio": epio_version or "version IRI not found",
            "hpo": hpo_version or "not used",
            "hpo_note": hpo_note,
        },
        parsed={
            "epio_classes": epio_n,
            "epio_with_label": len(epio_concepts),
            "epio_both": len(epio_buckets["both"]),
            "epio_native_both": sum(1 for c in epio_buckets["both"] if "fraunhofer.de" in c.source_id),
            "epio_parent_only": len(epio_buckets["parent_only"]),
            "epio_native_parent_only": sum(
                1 for c in epio_buckets["parent_only"] if "fraunhofer.de" in c.source_id
            ),
            "epio_syn_only": len(epio_buckets["syn_only"]),
            "hpo_terms": hpo_n,
            "hpo_both_not_in_epio": len(hpo_buckets["both"]),
            "hpo_overlap_removed": sum(1 for c in hpo_concepts if c.source_id in epio_ids),
        },
    )
    return pools, ""


def parent_input(concept: Concept) -> str:
    return (
        "What recorded direct parent classes does this ontology concept have?\n"
        f"concept_id: {concept.source_id}\n"
        f"label: {concept.label}\n"
        f"source: {concept.source}"
    )


def synonym_input(concept: Concept) -> str:
    return (
        "What synonyms are recorded for this ontology concept?\n"
        f"concept_id: {concept.source_id}\n"
        f"label: {concept.label}\n"
        f"source: {concept.source}"
    )


def make_parent_row(concept: Concept, split: str) -> dict:
    return {
        "task": "ontology_parent",
        "source": concept.source,
        "source_id": concept.source_id,
        "input": parent_input(concept),
        "target": {
            "concept_id": concept.source_id,
            "concept_label": concept.label,
            "parents": [
                {"parent_id": parent["parent_id"], "parent_label": parent["parent_label"]}
                for parent in concept.parents
            ],
        },
        "split": split,
    }


def make_synonym_row(concept: Concept, split: str) -> dict:
    return {
        "task": "ontology_synonym",
        "source": concept.source,
        "source_id": concept.source_id,
        "input": synonym_input(concept),
        "target": {
            "concept_id": concept.source_id,
            "concept_label": concept.label,
            "synonyms": [
                {"synonym": item["synonym"], "scope": item["scope"]}
                for item in concept.synonyms
            ],
        },
        "split": split,
    }


def concept_priority_queue(source: str, pools: OntologyPools, rng: random.Random) -> list[tuple[Concept, bool, bool]]:
    """Concepts in the order they should fill this source's row budget.

    EPIO's own fraunhofer.de classes come before imported classes in the same
    OWL file. A class with both a parent and a synonym is one concept and
    costs two rows, so it cannot land in two splits.
    """

    def shuffled(items: list[Concept]) -> list[Concept]:
        copied = list(items)
        rng.shuffle(copied)
        return copied

    both = pools.both[source]
    parent_only = pools.parent_only[source]
    syn_only = pools.syn_only[source]
    if source == "epio":
        def native(concept: Concept) -> bool:
            return "fraunhofer.de" in concept.source_id

        tiers = [
            (shuffled([c for c in both if native(c)]), True, True),
            (shuffled([c for c in parent_only if native(c)]), True, False),
            (shuffled([c for c in syn_only if native(c)]), False, True),
            (shuffled([c for c in both if not native(c)]), True, True),
            (shuffled([c for c in parent_only if not native(c)]), True, False),
            (shuffled([c for c in syn_only if not native(c)]), False, True),
        ]
    else:
        tiers = [
            (shuffled(both), True, True),
            (shuffled(parent_only), True, False),
            (shuffled(syn_only), False, True),
        ]
    queue: list[tuple[Concept, bool, bool]] = []
    for concepts, include_parent, include_syn in tiers:
        for concept in concepts:
            queue.append((concept, include_parent, include_syn))
    return queue


def take_concepts(queue: list[tuple[Concept, bool, bool]], budget: int) -> tuple[list[tuple[Concept, bool, bool]], int]:
    picked: list[tuple[Concept, bool, bool]] = []
    used = 0
    while queue and used < budget:
        cost = int(queue[0][1]) + int(queue[0][2])
        if used + cost <= budget:
            picked.append(queue.pop(0))
            used += cost
            continue
        fit = None
        for index, item in enumerate(queue):
            item_cost = int(item[1]) + int(item[2])
            if used + item_cost <= budget:
                fit = index
                break
        if fit is None:
            break
        item = queue.pop(fit)
        picked.append(item)
        used += int(item[1]) + int(item[2])
    return picked, used


def select_ontology(pools: OntologyPools) -> tuple[dict[str, dict[str, list[dict]]], list[str]]:
    sources = [
        source
        for source in ("epio", "hpo")
        if pools.both[source] or pools.parent_only[source] or pools.syn_only[source]
    ]
    rng = random.Random(SEED)
    queues = {source: concept_priority_queue(source, pools, rng) for source in sources}
    notes: list[str] = []
    rows: dict[str, dict[str, list[dict]]] = {
        "ontology_parent": {split: [] for split in SPLIT_ORDER},
        "ontology_synonym": {split: [] for split in SPLIT_ORDER},
    }
    if not sources:
        notes.append("No ontology concept had a parent or a synonym.")
        return rows, notes
    if "epio" in sources:
        notes.append(
            "EPIO rows prefer classes whose id is on fraunhofer.de, the ontology's own terms, "
            "before imported classes in the same OWL file. "
            f"Own classes with both a parent and a synonym: {pools.parsed.get('epio_native_both', 0)}. "
            f"Own classes with a parent only: {pools.parsed.get('epio_native_parent_only', 0)}."
        )

    for split in SPLIT_ORDER:
        budget = ONTOLOGY_CAP[split]
        share, extra = divmod(budget, len(sources))
        picked: list[tuple[Concept, bool, bool]] = []
        leftover = 0
        for index, source in enumerate(sources):
            source_budget = share + (1 if index < extra else 0) + leftover
            taken, used = take_concepts(queues[source], source_budget)
            picked.extend(taken)
            leftover = source_budget - used
        if leftover:
            notes.append(f"{split}: ontology rows {budget - leftover} of cap {budget}")
        for concept, include_parent, include_syn in picked:
            if include_parent and concept.parents:
                rows["ontology_parent"][split].append(make_parent_row(concept, split))
            if include_syn and concept.synonyms:
                rows["ontology_synonym"][split].append(make_synonym_row(concept, split))
        total = len(rows["ontology_parent"][split]) + len(rows["ontology_synonym"][split])
        if total > budget:
            raise RuntimeError(f"ontology {split} exceeded cap: {total} > {budget}")
    for task in ("ontology_parent", "ontology_synonym"):
        for split in SPLIT_ORDER:
            rows[task][split].sort(key=lambda row: (row["source"], row["source_id"]))
    return rows, notes


def xlsx_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = etree.fromstring(archive.read("xl/sharedStrings.xml"))
    strings = []
    for item in root.findall(f"{{{SSML}}}si"):
        strings.append("".join(node.text or "" for node in item.findall(f".//{{{SSML}}}t")))
    return strings


def xlsx_cell_value(cell: etree._Element, strings: list[str]) -> str | None:
    kind = cell.get("t")
    value = cell.find(f"{{{SSML}}}v")
    inline = cell.find(f"{{{SSML}}}is")
    if kind == "s" and value is not None and value.text:
        return strings[int(value.text)]
    if inline is not None:
        return "".join(node.text or "" for node in inline.findall(f".//{{{SSML}}}t"))
    if value is not None and value.text is not None:
        return value.text
    return None


def column_index(ref: str) -> int:
    letters = []
    for char in ref:
        if char.isalpha():
            letters.append(char)
        else:
            break
    number = 0
    for char in letters:
        number = number * 26 + (ord(char.upper()) - 64)
    return number


def read_xlsx_sheet(path: Path, sheet_name: str) -> tuple[dict[int, dict[int, str | None]], list[str]]:
    with zipfile.ZipFile(path) as archive:
        strings = xlsx_strings(archive)
        workbook = etree.fromstring(archive.read("xl/workbook.xml"))
        rels = etree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.get("Id"): rel.get("Target") for rel in rels}
        sheet_path = None
        names = []
        for sheet in workbook.findall(f".//{{{SSML}}}sheet"):
            name = sheet.get("name") or ""
            names.append(name)
            if name == sheet_name:
                target = targets[sheet.get(f"{{{OFC_REL}}}id")]
                if target.startswith("/"):
                    sheet_path = target.lstrip("/")
                elif target.startswith("xl/"):
                    sheet_path = target
                else:
                    sheet_path = "xl/" + target.lstrip("/")
        if sheet_path is None:
            raise ValueError(f"{path} has no sheet {sheet_name!r}; sheets={names}")
        root = etree.fromstring(archive.read(sheet_path))
        rows: dict[int, dict[int, str | None]] = {}
        for row in root.findall(f"{{{SSML}}}sheetData/{{{SSML}}}row"):
            number = int(row.get("r"))
            cells: dict[int, str | None] = {}
            for cell in row.findall(f"{{{SSML}}}c"):
                cells[column_index(cell.get("r"))] = xlsx_cell_value(cell, strings)
            rows[number] = cells
        return rows, names


def parse_count(value: str | None) -> int | float | None:
    text = norm_ws(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if number <= 0:
        return None
    if number.is_integer():
        return int(number)
    return number


def find_semio_xlsx() -> Path | None:
    files = [
        path
        for path in (ROOT / "data" / "semio2brain").rglob("*")
        if path.is_file() and path.suffix.lower() == ".xlsx"
    ]
    if not files:
        return None
    files.sort(key=lambda path: path.stat().st_size, reverse=True)
    return files[0]


@dataclass
class SemioRecord:
    article: str
    excel_row: int
    semiology: str
    category: str
    reported_localisation: str | None
    regions: list[dict]
    weights: dict[str, float]


def load_semiology() -> tuple[list[dict], list[str], dict]:
    path = find_semio_xlsx()
    notes = []
    meta = {"path": None, "articles": 0, "clean_rows": 0, "dropped_rows": 0, "dropped_articles": 0}
    if path is None:
        return [], ["skipped: no .xlsx under data/semio2brain"], meta
    meta["path"] = str(path.relative_to(ROOT))
    with zipfile.ZipFile(path) as archive:
        workbook = etree.fromstring(archive.read("xl/workbook.xml"))
        names = [sheet.get("name") for sheet in workbook.findall(f".//{{{SSML}}}sheet")]
    if "Main" not in names:
        return [], [f"skipped: {meta['path']} has no sheet named Main (sheets: {names})"], meta
    rows, _names = read_xlsx_sheet(path, "Main")
    header_row = None
    for number in sorted(rows):
        values = {norm_ws(value) for value in rows[number].values() if norm_ws(value)}
        if "Reported Semiology" in values and "Reference" in values and "TL" in values:
            header_row = number
            break
    if header_row is None:
        return [], [f"skipped: {meta['path']} Main sheet has no Reported Semiology / Reference / TL header"], meta
    header = {
        index: norm_ws(value)
        for index, value in rows[header_row].items()
        if norm_ws(value)
    }

    def unique_column(name: str) -> int | None:
        hits = [index for index, header_name in header.items() if header_name == name]
        if len(hits) != 1:
            return None
        return hits[0]

    reference_col = unique_column("Reference")
    semiology_col = unique_column("Reported Semiology")
    if reference_col is None or semiology_col is None:
        return [], [f"skipped: Reference or Reported Semiology column is missing or duplicated in {meta['path']}"], meta
    localisation_col = unique_column("Reported Localisation")
    category_col = unique_column("Semiology Category")
    if localisation_col is None:
        notes.append("Main sheet has no single 'Reported Localisation' column; coded region columns were still used")

    region_columns: list[tuple[int, str, str]] = []
    current_top = None
    for index in sorted(header):
        name = header[index]
        if name == "TL":
            current_top = name
        if current_top is None:
            continue
        if name in TOP_LEVEL_SET:
            current_top = name
        region_columns.append((index, name, current_top))
        if name == "Perisylvian":
            break
    if not region_columns or region_columns[0][1] != "TL" or region_columns[-1][1] != "Perisylvian":
        return [], [f"skipped: could not locate region columns TL through Perisylvian in {meta['path']}"], meta

    records: list[SemioRecord] = []
    article = ""
    for number in sorted(row for row in rows if row > header_row):
        cells = rows[number]
        reference = norm_ws(cells.get(reference_col))
        if reference and reference != "Reference":
            article = reference
        semiology = norm_ws(cells.get(semiology_col))
        if not semiology or not article:
            continue
        category = norm_ws(cells.get(category_col)) if category_col is not None else ""
        reported = norm_ws(cells.get(localisation_col)) if localisation_col is not None else ""
        regions = []
        weights: dict[str, float] = defaultdict(float)
        for index, name, top in region_columns:
            count = parse_count(cells.get(index))
            if count is None:
                continue
            regions.append({"column": name, "count": count})
            weights[top] += float(count)
        if not regions and not reported:
            continue
        records.append(
            SemioRecord(
                article=article,
                excel_row=number,
                semiology=semiology,
                category=category,
                reported_localisation=reported or None,
                regions=regions,
                weights=dict(weights),
            )
        )

    grouped: dict[str, list[SemioRecord]] = defaultdict(list)
    for record in records:
        grouped[record.article].append(record)

    def article_stratum(items: list[SemioRecord]) -> str:
        totals: dict[str, float] = defaultdict(float)
        text_only = 0
        for item in items:
            if item.weights:
                for name, weight in item.weights.items():
                    totals[name] += weight
            elif item.reported_localisation:
                text_only += 1
        if totals:
            best = max(totals.values())
            names = sorted(name for name, weight in totals.items() if weight == best)
            return "+".join(names)
        if text_only:
            return "Reported Localisation"
        return "unassigned"

    groups = []
    for article_id, items in grouped.items():
        groups.append(
            {
                "key": article_id,
                "stratum": article_stratum(items),
                "n": len(items),
                "payload": items,
            }
        )
    assigned, dropped = pack_groups(groups, SEMIOLOGY_CAP, SEED)
    built: dict[str, list[dict]] = {split: [] for split in SPLIT_ORDER}
    stratum_counts: dict[str, dict[str, int]] = {split: defaultdict(int) for split in SPLIT_ORDER}
    for split, group_list in assigned.items():
        for group in group_list:
            stratum_counts[split][group["stratum"]] += group["n"]
            for record in sorted(group["payload"], key=lambda item: item.excel_row):
                built[split].append(semio_row(record, split))
    meta.update(
        {
            "articles": len(groups),
            "clean_rows": len(records),
            "dropped_articles": len(dropped),
            "dropped_rows": sum(group["n"] for group in dropped),
            "region_columns": len(region_columns),
            "sheet_names": names,
            "stratum_counts": {split: dict(counts) for split, counts in stratum_counts.items()},
            "rows_written": {split: len(built[split]) for split in SPLIT_ORDER},
        }
    )
    if sum(meta["rows_written"].values()) == 0:
        notes.append(f"skipped: {meta['path']} produced no semiology row with a localization")
    notes.append(
        f"Semio2Brain file {meta['path']}: {meta['clean_rows']} clean rows in {meta['articles']} articles; "
        f"dropped {meta['dropped_articles']} articles ({meta['dropped_rows']} rows) to stay inside the caps"
    )
    return flatten_task(built), notes, meta


def semio_row(record: SemioRecord, split: str) -> dict:
    lines = [f"Reported Semiology: {record.semiology}"]
    if record.category:
        lines.append(f"Semiology Category: {record.category}")
    target = {
        "Reported Localisation": record.reported_localisation,
        "regions": record.regions,
        "certainty": CERTAINTY,
    }
    if target["certainty"] != CERTAINTY:
        raise RuntimeError("certainty string was altered")
    return {
        "task": "semiology_localization",
        "source": "semio2brain",
        "source_id": f"r{record.excel_row}\t{record.article}",
        "input": "\n".join(lines),
        "target": target,
        "split": split,
    }


def flatten_task(by_split: dict[str, list[dict]]) -> dict[str, dict[str, list[dict]]]:
    return {"semiology_localization": by_split}


def pack_groups(groups: list[dict], targets: dict[str, int], seed: int) -> tuple[dict[str, list[dict]], list[dict]]:
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for group in groups:
        by_stratum[group["stratum"]].append(group)
    for stratum in by_stratum:
        rng.shuffle(by_stratum[stratum])
    order = sorted(by_stratum, key=lambda name: (len(by_stratum[name]), name))
    queues = {name: deque(by_stratum[name]) for name in order}
    remaining = dict(targets)
    assigned_n = {split: 0 for split in targets}
    assigned = {split: [] for split in targets}
    skipped: list[dict] = []
    while any(queues[name] for name in order):
        for name in order:
            if not queues[name]:
                continue
            group = queues[name].popleft()
            candidates = [split for split in targets if remaining[split] >= group["n"]]
            if not candidates:
                skipped.append(group)
                continue
            split = min(
                candidates,
                key=lambda item: (assigned_n[item] / targets[item], SPLIT_ORDER.index(item)),
            )
            assigned[split].append(group)
            assigned_n[split] += group["n"]
            remaining[split] -= group["n"]
    still = []
    for group in sorted(skipped, key=lambda item: (item["n"], item["key"])):
        candidates = [split for split in targets if remaining[split] >= group["n"]]
        if not candidates:
            still.append(group)
            continue
        split = min(
            candidates,
            key=lambda item: (assigned_n[item] / targets[item], SPLIT_ORDER.index(item)),
        )
        assigned[split].append(group)
        assigned_n[split] += group["n"]
        remaining[split] -= group["n"]
    return assigned, still


def prose_fraction(text: str) -> tuple[float, int]:
    nonempty = [line.strip() for line in text.splitlines() if line.strip()]
    if not nonempty:
        return 1.0, 0
    long_lines = [line for line in nonempty if len(line) > 120 or len(line.split()) > 18]
    return len(long_lines) / len(nonempty), len(nonempty)


def parse_indented_pairs(text: str) -> list[tuple[str, str]]:
    """Parent-child pairs from an indented or markdown outline of short terms.

    Prose dumps do not take this path: a line longer than a term is ignored,
    and a file that is mostly prose is rejected by the caller.
    """
    stack: list[tuple[int, str]] = []
    pairs: list[tuple[str, str]] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        heading = re.match(r"^(#{1,6})\s+(\S.*)$", raw.strip())
        if heading:
            depth = len(heading.group(1))
            term = norm_ws(heading.group(2))
        else:
            indent = 0
            for char in raw:
                if char == " ":
                    indent += 1
                elif char == "\t":
                    indent += 4
                else:
                    break
            term = norm_ws(re.sub(r"^([-*•]|\d+[.)])\s+", "", raw.strip()))
            depth = indent // 2
        if not term or len(term) > 80 or len(term.split()) > 12:
            continue
        if term.endswith(".") and len(term.split()) > 4:
            continue
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if stack and depth > stack[-1][0]:
            pairs.append((stack[-1][1], term))
        elif stack and depth == 0:
            pass
        stack.append((depth, term))
    # Indent 0 never records a parent. Markdown headings do, because a child
    # heading is deeper. Flat prose therefore yields no pairs.
    deduped = []
    seen = set()
    for parent, child in pairs:
        if parent.casefold() == child.casefold():
            continue
        key = (parent, child)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(key)
    return deduped


def load_classification() -> tuple[dict[str, dict[str, list[dict]]], list[str]]:
    empty = {"classification": {split: [] for split in SPLIT_ORDER}}
    files = sorted((ROOT / "data" / "ilae").glob("*.txt"))
    if not files:
        return empty, ["skipped: no data/ilae/*.txt"]
    notes = []
    items = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        fraction, n_lines = prose_fraction(text)
        pairs = parse_indented_pairs(text)
        if fraction > 0.15 or len(pairs) < 8:
            notes.append(
                f"skipped {path.name}: {n_lines} nonempty lines, {fraction:.0%} longer than a term, "
                f"{len(pairs)} indented parent-child pairs. The file is a prose extract, not a type list. "
                "No classification labels were guessed."
            )
            continue
        for parent, child in pairs:
            items.append((path.name, parent, child))
    if not items:
        return empty, notes
    groups = []
    for filename, parent, child in items:
        groups.append(
            {
                "key": f"ilae:{filename}:{parent} >> {child}",
                "stratum": parent,
                "n": 1,
                "payload": {"filename": filename, "parent": parent, "child": child},
            }
        )
    assigned, dropped = pack_groups(groups, CLASSIFICATION_CAP, SEED)
    rows = {split: [] for split in SPLIT_ORDER}
    for split, group_list in assigned.items():
        for group in group_list:
            payload = group["payload"]
            rows[split].append(
                {
                    "task": "classification",
                    "source": "ilae",
                    "source_id": group["key"],
                    "input": (
                        "What is the parent of this ILAE classification term?\n"
                        f"term: {payload['child']}\n"
                        f"list: {payload['filename']}"
                    ),
                    "target": {
                        "concept_id": payload["child"],
                        "parent": payload["parent"],
                    },
                    "split": split,
                }
            )
    if dropped:
        notes.append(f"classification dropped {len(dropped)} items to stay inside the caps")
    notes.append(f"classification kept {sum(len(rows[split]) for split in rows)} parent-child items")
    return {"classification": rows}, notes


def frequency_note_affirms(note: str) -> tuple[bool, str]:
    lowered = note.lower()
    absence = [
        marker
        for marker in (
            "letters: 0",
            "no letter files",
            "none were created",
            "label field names: none",
            "there is no schema",
            "has not been released",
            "not been released",
            "will release the data soon",
            "no csv, tsv, json",
        )
        if marker in lowered
    ]
    affirms = any(
        phrase in lowered
        for phrase in (
            "real letter text and labels are present",
            "letter text is present",
            "letters are present",
            "labels are present",
            "contains letter text",
        )
    ) and "label" in lowered
    if absence and not affirms:
        return False, (
            "skipped: data/synthetic_letters/FIELD_NOTE.md says real letter text and labels "
            "are not present (" + "; ".join(absence) + "). seizure_frequency was not built."
        )
    if not affirms:
        return False, (
            "skipped: data/synthetic_letters/FIELD_NOTE.md does not say that real letter text "
            "and labels are present. seizure_frequency was not built."
        )
    return True, "field note says letter text and labels are present"


LETTER_COLUMNS = (
    "letter_text",
    "clinical_letter",
    "synthetic_letter",
    "letter_body",
    "letter",
    "note_text",
    "document_text",
    "text",
)
LABEL_COLUMNS = (
    "seizure_frequency",
    "frequency_label",
    "seizures_per_month",
    "frequency",
    "label",
)
EVIDENCE_COLUMNS = ("evidence_span", "evidence", "span", "rationale")
ID_COLUMNS = ("letter_id", "source_id", "id", "uid")


def pick_column(names: list[str], options: tuple[str, ...]) -> str | None:
    lookup = {name.strip().lower(): name for name in names}
    for option in options:
        if option in lookup:
            return lookup[option]
    return None


def is_lfs_pointer(text: str) -> bool:
    return text.lstrip().startswith("version https://git-lfs.github.com/spec")


def records_from_table(path: Path) -> tuple[list[dict], str]:
    if path.suffix.lower() == ".jsonl":
        records = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                return [], f"{path.name} is not a JSON object per line"
            records.append(item)
        return records, ""
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
            return payload, ""
        if isinstance(payload, dict):
            for key in ("data", "letters", "rows", "examples"):
                value = payload.get(key)
                if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                    return value, ""
        return [], f"{path.name} is JSON without a list of objects"
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not reader.fieldnames:
            return [], f"{path.name} has no header"
        return [dict(row) for row in reader], ""


def rows_from_frequency_records(records: list[dict], filename: str) -> tuple[list[dict], str]:
    if not records:
        return [], f"{filename} is empty"
    columns = list(records[0].keys())
    letter_col = pick_column(columns, LETTER_COLUMNS)
    label_col = pick_column(columns, LABEL_COLUMNS)
    if letter_col is None or label_col is None:
        return [], (
            f"{filename} columns {columns} have no obvious letter-text column and label column. "
            "Rows were not guessed."
        )
    evidence_col = pick_column(columns, EVIDENCE_COLUMNS)
    id_col = pick_column(columns, ID_COLUMNS)
    groups = []
    for index, record in enumerate(records, start=1):
        letter = record.get(letter_col)
        label = record.get(label_col)
        letter_text = letter if isinstance(letter, str) else "" if letter is None else str(letter)
        if is_lfs_pointer(letter_text):
            return [], f"{filename} contains a Git LFS pointer, not letter text"
        letter_text = letter_text.strip()
        if label is None or (isinstance(label, str) and not label.strip()):
            continue
        if not letter_text:
            continue
        label_text = label.strip() if isinstance(label, str) else str(label)
        if id_col and record.get(id_col) not in (None, ""):
            source_id = f"synthetic:{filename}:{record.get(id_col)}"
        else:
            source_id = f"synthetic:{filename}:row{index}"
        target = {label_col: label if not isinstance(label, str) else label_text}
        evidence = record.get(evidence_col) if evidence_col else None
        if evidence not in (None, ""):
            target[evidence_col] = evidence
        groups.append(
            {
                "key": source_id,
                "stratum": label_text,
                "n": 1,
                "payload": {
                    "source_id": source_id,
                    "input": letter_text,
                    "target": target,
                },
            }
        )
    return groups, ""


def load_frequency() -> tuple[dict[str, dict[str, list[dict]]], list[str]]:
    empty = {"seizure_frequency": {split: [] for split in SPLIT_ORDER}}
    note_path = ROOT / "data" / "synthetic_letters" / "FIELD_NOTE.md"
    if not note_path.exists():
        return empty, [
            "skipped: data/synthetic_letters/FIELD_NOTE.md is missing, so seizure_frequency was not built"
        ]
    note = note_path.read_text(encoding="utf-8", errors="replace")
    affirmed, reason = frequency_note_affirms(note)
    if not affirmed:
        return empty, [reason]
    data_files = []
    for path in (ROOT / "data" / "synthetic_letters").rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts:
            continue
        if path.name == "FIELD_NOTE.md" or path.suffix.lower() in {".md", ".py", ".r"}:
            continue
        if path.suffix.lower() in {".jsonl", ".json", ".csv", ".tsv"}:
            data_files.append(path)
    if not data_files:
        return empty, [
            reason + " No json, jsonl, csv, or tsv letter file was on disk, so no frequency row was written."
        ]
    groups = []
    notes = [reason]
    for path in sorted(data_files):
        head = path.read_text(encoding="utf-8", errors="replace")[:200]
        if is_lfs_pointer(head):
            notes.append(f"skipped {path.name}: Git LFS pointer")
            continue
        try:
            records, problem = records_from_table(path)
        except (json.JSONDecodeError, csv.Error, UnicodeError) as exc:
            notes.append(f"skipped {path.name}: {exc}")
            continue
        if problem:
            notes.append(problem)
            continue
        file_groups, problem = rows_from_frequency_records(records, path.name)
        if problem:
            notes.append(problem)
            continue
        groups.extend(file_groups)
    if not groups:
        notes.append("seizure_frequency was not built because no file had both letter text and a label column")
        return empty, notes
    assigned, dropped = pack_groups(groups, FREQUENCY_CAP, SEED)
    rows = {split: [] for split in SPLIT_ORDER}
    for split, group_list in assigned.items():
        for group in group_list:
            payload = group["payload"]
            rows[split].append(
                {
                    "task": "seizure_frequency",
                    "source": "synthetic_letters",
                    "source_id": payload["source_id"],
                    "input": payload["input"],
                    "target": payload["target"],
                    "split": split,
                }
            )
    if dropped:
        notes.append(f"frequency dropped {len(dropped)} letters to stay inside the caps")
    return {"seizure_frequency": rows}, notes


def article_from_source_id(source: str, source_id: str) -> str | None:
    if source != "semio2brain" or "\t" not in source_id:
        return None
    return source_id.split("\t", 1)[1]


def leakage_report(rows: list[dict]) -> tuple[bool, str]:
    splits_for_id: dict[str, set[str]] = defaultdict(set)
    splits_for_article: dict[str, set[str]] = defaultdict(set)
    by_split = defaultdict(int)
    for row in rows:
        splits_for_id[row["source_id"]].add(row["split"])
        by_split[row["split"]] += 1
        article = article_from_source_id(row["source"], row["source_id"])
        if article:
            splits_for_article[article].add(row["split"])
    leaked_ids = sorted(source_id for source_id, splits in splits_for_id.items() if len(splits) > 1)
    leaked_articles = sorted(
        article for article, splits in splits_for_article.items() if len(splits) > 1
    )
    passed = not leaked_ids and not leaked_articles
    lines = [
        f"result: {'PASS' if passed else 'FAIL'}",
        f"rows_checked: {len(rows)}",
        f"source_ids_checked: {len(splits_for_id)}",
        f"source_ids_in_more_than_one_split: {len(leaked_ids)}",
        f"semio2brain_articles_checked: {len(splits_for_article)}",
        f"semio2brain_articles_in_more_than_one_split: {len(leaked_articles)}",
        "rows_by_split:",
    ]
    for split in SPLIT_ORDER:
        lines.append(f"  {split}: {by_split[split]}")
    if leaked_ids:
        lines.append("leaked_source_ids:")
        lines.extend(f"  {source_id}" for source_id in leaked_ids[:20])
    if leaked_articles:
        lines.append("leaked_articles:")
        lines.extend(f"  {article[:180]}" for article in leaked_articles[:20])
    if passed:
        lines.append("No source_id appears in more than one split.")
        lines.append("No Semio2Brain article appears in more than one split.")
    return passed, "\n".join(lines) + "\n"


def count_rows(bundle: dict[str, dict[str, list[dict]]]) -> dict[str, dict[str, int]]:
    counts = {task: {split: 0 for split in SPLIT_ORDER} for task in TASKS}
    for task, by_split in bundle.items():
        for split, rows in by_split.items():
            counts[task][split] = len(rows)
    return counts


def validate_rows(rows: list[dict]) -> None:
    required = ["task", "source", "source_id", "input", "target", "split"]
    for row in rows:
        if list(row) != required and set(row) != set(required):
            missing = [key for key in required if key not in row]
            if missing:
                raise RuntimeError(f"row missing {missing}")
        if row["split"] not in SPLIT_ORDER:
            raise RuntimeError(f"bad split {row['split']}")
        if not isinstance(row["target"], dict):
            raise RuntimeError("target is not an object")
        if not row["source_id"] or not str(row["input"]).strip():
            raise RuntimeError("empty source_id or input")
        if row["task"] == "semiology_localization":
            if row["target"].get("certainty") != CERTAINTY:
                raise RuntimeError("semiology certainty was not the required source-association string")
        if row["task"] == "ontology_parent":
            parents = row["target"].get("parents") or []
            if not parents or not row["target"].get("concept_id"):
                raise RuntimeError("ontology_parent row missing concept id or parent")
        if row["task"] == "ontology_synonym":
            synonyms = row["target"].get("synonyms") or []
            if not synonyms or not row["target"].get("concept_id"):
                raise RuntimeError("ontology_synonym row missing concept id or synonym")


def assert_caps(counts: dict[str, dict[str, int]]) -> None:
    combined = {
        split: counts["ontology_parent"][split] + counts["ontology_synonym"][split]
        for split in SPLIT_ORDER
    }
    for split, cap in ONTOLOGY_CAP.items():
        if combined[split] > cap:
            raise RuntimeError(f"ontology {split} {combined[split]} exceeds {cap}")
    for split, cap in SEMIOLOGY_CAP.items():
        if counts["semiology_localization"][split] > cap:
            raise RuntimeError(f"semiology {split} exceeds {cap}")
    for split, cap in FREQUENCY_CAP.items():
        if counts["seizure_frequency"][split] > cap:
            raise RuntimeError(f"frequency {split} exceeds {cap}")
    for split, cap in CLASSIFICATION_CAP.items():
        if counts["classification"][split] > cap:
            raise RuntimeError(f"classification {split} exceeds {cap}")


def layer_b_files() -> list[str]:
    if not LAYER_B.exists():
        return []
    return sorted(str(path.relative_to(LAYER_B)) for path in LAYER_B.rglob("*") if path.is_file())


def render_status(
    counts: dict[str, dict[str, int]],
    notes: list[str],
    leakage_text: str,
    ontology_meta: dict,
    semio_meta: dict,
    forced: bool,
) -> str:
    combined = {
        split: counts["ontology_parent"][split] + counts["ontology_synonym"][split]
        for split in SPLIT_ORDER
    }

    def shortfall(actual: int, cap: int, skipped: bool) -> str:
        if skipped and actual == 0:
            return "skipped"
        gap = cap - actual
        return "0" if gap <= 0 else str(gap)

    def is_skipped(name: str) -> bool:
        if name == "ontology combined":
            return combined["train"] + combined["dev"] + combined["test"] == 0
        actual = counts[name]
        if any(actual.values()):
            return False
        blob = " ".join(notes).lower()
        if name == "seizure_frequency":
            return "seizure_frequency" in blob or "frequency" in blob
        if name == "classification":
            return "classification" in blob
        if name == "semiology_localization":
            return "semio" in blob
        return "skipped" in blob

    lines = [
        "# Layer A build status",
        "",
        "These labels are inherited from the public sources and have not been reviewed by an epileptologist.",
        "",
        "EpSO was not read and was not downloaded. No model weights were downloaded and no training was started.",
        "",
        "## Counts",
        "",
        "| task | train | dev | test | v1 max train | v1 max dev | v1 max test | shortfall train | shortfall dev | shortfall test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display = [
        ("ontology_parent", None),
        ("ontology_synonym", None),
        ("ontology combined", ONTOLOGY_CAP),
        ("semiology_localization", SEMIOLOGY_CAP),
        ("seizure_frequency", FREQUENCY_CAP),
        ("classification", CLASSIFICATION_CAP),
    ]
    for name, cap in display:
        if name == "ontology combined":
            actual = combined
        else:
            actual = counts[name]
        if cap is None:
            lines.append(
                f"| {name} | {actual['train']} | {actual['dev']} | {actual['test']} |  |  |  |  |  |  |"
            )
        else:
            lines.append(
                "| {name} | {train} | {dev} | {test} | {ct} | {cd} | {ce} | {st} | {sd} | {se} |".format(
                    name=name,
                    train=actual["train"],
                    dev=actual["dev"],
                    test=actual["test"],
                    ct=cap["train"],
                    cd=cap["dev"],
                    ce=cap["test"],
                    st=shortfall(actual["train"], cap["train"], is_skipped(name)),
                    sd=shortfall(actual["dev"], cap["dev"], is_skipped(name)),
                    se=shortfall(actual["test"], cap["test"], is_skipped(name)),
                )
            )
    lines.extend(
        [
            "",
            "Ontology v1 maxima apply to ontology_parent and ontology_synonym together. "
            "The two tasks share a concept id, so a concept stays in one split.",
            "",
            "Sampling seed: {seed}. Where a source had more clean rows than the cap, "
            "the cap was filled and the rest were left out. No row was invented.".format(seed=SEED),
            "",
            "## Sources",
            "",
        ]
    )
    if ontology_meta:
        parsed = ontology_meta.get("parsed", {})
        versions = ontology_meta.get("versions", {})
        lines.append(
            f"- EPIO `{versions.get('epio', '')}`: {parsed.get('epio_classes', 0)} class elements, "
            f"{parsed.get('epio_with_label', 0)} with a label, "
            f"{parsed.get('epio_both', 0)} with both a named parent and a synonym, "
            f"{parsed.get('epio_parent_only', 0)} with a parent only."
        )
        lines.append(f"- HPO: {versions.get('hpo_note', 'not used')}.")
        if parsed.get("hpo_terms"):
            lines.append(
                f"- HPO concepts with both a parent and a synonym, after removing ids already in EPIO: "
                f"{parsed.get('hpo_both_not_in_epio', 0)} "
                f"(overlap removed: {parsed.get('hpo_overlap_removed', 0)})."
            )
            lines.append(
                "- Each split's ontology cap is divided evenly between EPIO and HPO. "
                "Within EPIO, fraunhofer.de classes are taken before imported classes in the same file. "
                "A class with both a parent and a synonym contributes both rows and stays in one split. "
                "HPO terms whose id is already in EPIO are not repeated."
            )
        lines.append("- Mondo and Uberon files, if present, were not converted.")
    lines.append("- EpSO: not present and not read.")
    if semio_meta.get("path"):
        lines.append(
            f"- Semio2Brain `{semio_meta['path']}`, sheet Main, "
            f"{semio_meta.get('region_columns', 0)} region columns from TL through Perisylvian. "
            f"Clean rows {semio_meta.get('clean_rows', 0)} in {semio_meta.get('articles', 0)} articles. "
            f"Dropped {semio_meta.get('dropped_articles', 0)} articles "
            f"({semio_meta.get('dropped_rows', 0)} rows) so the caps were not exceeded. "
            "Every row from one Reference stays in one split. "
            "The split stratum is the top-level header with the largest summed cell count "
            "in that article. There is no certainty column; every target uses the fixed "
            "source-association sentence and none is marked confirmed."
        )
    info = [note for note in notes if not note.lower().startswith("skipped")]
    skipped = [note for note in notes if note.lower().startswith("skipped")]
    if info:
        lines.extend(["", "## Build notes", ""])
        for note in info:
            lines.append(f"- {note}")
    lines.extend(["", "## Skipped or unused", ""])
    if skipped:
        for note in skipped:
            lines.append(f"- {note}")
    else:
        lines.append("- No task was skipped.")
    lines.extend(
        [
            "",
            "## Leakage",
            "",
            "Result file: `data/epi_bench/layer_a/LEAKAGE_CHECK.txt`.",
            "",
            "```",
            leakage_text.rstrip(),
            "```",
            "",
            "## Hash",
            "",
            "Hash file: `data/epi_bench/layer_a/HASHES.txt`.",
            "",
            "It covers the JSONL files in `data/epi_bench/layer_a/` (the test split). "
            "Those files were not modified after the hash was written.",
            "",
        ]
    )
    if forced:
        lines.append(
            "This run passed `--force`. An existing HASHES.txt was deleted, Layer A was rebuilt, and the files were hashed again."
        )
        lines.append("")
    b_files = layer_b_files()
    if b_files:
        lines.append(
            "`data/epi_bench/layer_b/` was not written by this script, but it is not empty: "
            + ", ".join(b_files)
        )
    else:
        lines.append("`data/epi_bench/layer_b/` was left empty. No file was written there.")
    lines.extend(
        [
            "",
            "These labels are inherited from the public sources and have not been reviewed by an epileptologist.",
            "",
        ]
    )
    return "\n".join(lines)


def collect_bundle() -> tuple[dict, list[str], dict, dict]:
    notes: list[str] = []
    bundle: dict[str, dict[str, list[dict]]] = {
        task: {split: [] for split in SPLIT_ORDER} for task in TASKS
    }
    pools, problem = build_ontology_pools()
    ontology_meta: dict = {}
    if pools is None:
        notes.append(problem)
    else:
        ontology_rows, ontology_notes = select_ontology(pools)
        notes.extend(ontology_notes)
        bundle.update(ontology_rows)
        ontology_meta = {"versions": pools.versions, "parsed": pools.parsed}
    semio_rows, semio_notes, semio_meta = load_semiology()
    notes.extend(semio_notes)
    for task, by_split in semio_rows.items():
        bundle[task] = by_split
    frequency_rows, frequency_notes = load_frequency()
    notes.extend(frequency_notes)
    for task, by_split in frequency_rows.items():
        bundle[task] = by_split
    class_rows, class_notes = load_classification()
    notes.extend(class_notes)
    for task, by_split in class_rows.items():
        bundle[task] = by_split
    return bundle, notes, ontology_meta, semio_meta


def all_rows(bundle: dict) -> list[dict]:
    rows = []
    for by_split in bundle.values():
        for split_rows in by_split.values():
            rows.extend(split_rows)
    return rows


def write_outputs(bundle: dict) -> list[Path]:
    """Write test JSONL into Layer A first, then train and dev."""
    written = []
    LAYER_A.mkdir(parents=True, exist_ok=True)
    INSTRUCT.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        test_rows = bundle[task]["test"]
        if not test_rows:
            continue
        if any(row["split"] != "test" for row in test_rows):
            raise RuntimeError(f"{task} test file contains a non-test row")
        path = LAYER_A / f"{task}.test.jsonl"
        write_jsonl(path, test_rows)
        written.append(path)
    for task in TASKS:
        for split, suffix in (("train", "train"), ("dev", "dev")):
            rows = bundle[task][split]
            if not rows:
                continue
            if any(row["split"] != split for row in rows):
                raise RuntimeError(f"{task} {split} file contains another split")
            path = INSTRUCT / f"{task}.{suffix}.jsonl"
            write_jsonl(path, rows)
            written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SESLM Layer A from local public sources")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if data/epi_bench/layer_a/HASHES.txt exists",
    )
    args = parser.parse_args()
    hash_path = LAYER_A / "HASHES.txt"
    before_layer_b = layer_b_files()
    if hash_path.exists() and not args.force:
        print(
            "Refusing to overwrite data/epi_bench/layer_a because HASHES.txt exists. Pass --force to rebuild.",
            file=sys.stderr,
        )
        return 2
    if args.force and hash_path.exists():
        clear_outputs()
    elif any(path.exists() for path in output_paths()):
        clear_outputs()

    bundle, notes, ontology_meta, semio_meta = collect_bundle()
    rows = all_rows(bundle)
    validate_rows(rows)
    counts = count_rows(bundle)
    assert_caps(counts)
    passed, leakage_text = leakage_report(rows)
    if not passed:
        print(leakage_text, file=sys.stderr)
        print("Leakage check failed in memory. No files were written.", file=sys.stderr)
        return 1

    written = write_outputs(bundle)
    reread = []
    for path in written:
        if path.suffix == ".jsonl":
            reread.extend(read_jsonl(path))
    if len(reread) != len(rows):
        clear_outputs()
        print("Reread row count did not match. Outputs removed.", file=sys.stderr)
        return 1
    passed, leakage_text = leakage_report(reread)
    stratum_counts = semio_meta.get("stratum_counts") or {}
    if stratum_counts:
        extra = ["", "semio2brain_rows_by_split_and_top_level_stratum:"]
        for split in SPLIT_ORDER:
            counts_for_split = stratum_counts.get(split) or {}
            for stratum in sorted(counts_for_split):
                extra.append(f"  {split}\t{counts_for_split[stratum]}\t{stratum}")
        leakage_text = leakage_text.rstrip() + "\n" + "\n".join(extra) + "\n"
    leakage_path = LAYER_A / "LEAKAGE_CHECK.txt"
    # Leakage file is written before the hash, and is not itself a JSONL.
    leakage_path.write_text(leakage_text, encoding="utf-8")
    if not passed:
        print(leakage_text, file=sys.stderr)
        print("Leakage check failed after write. HASHES.txt was not written.", file=sys.stderr)
        return 1

    jsonl_paths = sorted(path for path in written if path.parent == LAYER_A and path.suffix == ".jsonl")
    hash_lines = [f"{sha256_file(path)}  {path.name}" for path in jsonl_paths]
    hash_path.write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
    # Layer A JSONL files are not opened for writing after this point.
    if layer_b_files() != before_layer_b:
        print("layer_b changed during the build. That should not happen.", file=sys.stderr)
        return 1
    status = render_status(counts, notes, leakage_text, ontology_meta, semio_meta, args.force)
    STATUS_PATH.write_text(status, encoding="utf-8")
    print(status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
