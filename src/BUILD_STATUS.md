# Layer A build status

These labels are inherited from the public sources and have not been reviewed by an epileptologist.

EpSO was not read and was not downloaded. No model weights were downloaded and no training was started.

## Counts

| task | train | dev | test | v1 max train | v1 max dev | v1 max test | shortfall train | shortfall dev | shortfall test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ontology_parent | 1172 | 122 | 100 |  |  |  |  |  |  |
| ontology_synonym | 828 | 78 | 100 |  |  |  |  |  |  |
| ontology combined | 2000 | 200 | 200 | 2000 | 200 | 200 | 0 | 0 | 0 |
| semiology_localization | 1998 | 200 | 299 | 2000 | 200 | 300 | 2 | 0 | 1 |
| seizure_frequency | 0 | 0 | 0 | 3000 | 300 | 300 | skipped | skipped | skipped |
| classification | 0 | 0 | 0 | 1000 | 150 | 200 | skipped | skipped | skipped |

Ontology v1 maxima apply to ontology_parent and ontology_synonym together. The two tasks share a concept id, so a concept stays in one split.

Sampling seed: 20261212. Where a source had more clean rows than the cap, the cap was filled and the rest were left out. No row was invented.

## Sources

- EPIO `https://bio.scai.fraunhofer.de/ontology/epilepsy/2021-05-28/EPIO.owl`: 1916 class elements, 1914 with a label, 1042 with both a named parent and a synonym, 859 with a parent only.
- HPO: hp.obo data-version hp/releases/2026-12-09 (20606 term stanzas).
- HPO concepts with both a parent and a synonym, after removing ids already in EPIO: 11384 (overlap removed: 271).
- Each split's ontology cap is divided evenly between EPIO and HPO. Within EPIO, fraunhofer.de classes are taken before imported classes in the same file. A class with both a parent and a synonym contributes both rows and stays in one split. HPO terms whose id is already in EPIO are not repeated.
- Mondo and Uberon files, if present, were not converted.
- EpSO: not present and not read.
- Semio2Brain `data/semio2brain/thenineteen-Semio2Brain-Database-fad76bb/Semio2Brain Database.xlsx`, sheet Main, 103 region columns from TL through Perisylvian. Clean rows 2554 in 307 articles. Dropped 4 articles (57 rows) so the caps were not exceeded. Every row from one Reference stays in one split. The split stratum is the top-level header with the largest summed cell count in that article. There is no certainty column; every target uses the fixed source-association sentence and none is marked confirmed.

## Build notes

- EPIO rows prefer classes whose id is on fraunhofer.de, the ontology's own terms, before imported classes in the same OWL file. Own classes with both a parent and a synonym: 78. Own classes with a parent only: 387.
- Semio2Brain file data/semio2brain/thenineteen-Semio2Brain-Database-fad76bb/Semio2Brain Database.xlsx: 2554 clean rows in 307 articles; dropped 4 articles (57 rows) to stay inside the caps

## Skipped or unused

- skipped: data/synthetic_letters/FIELD_NOTE.md says real letter text and labels are not present (letters: 0; no letter files; none were created; label field names: none; there is no schema; has not been released; not been released; will release the data soon; no csv, tsv, json). seizure_frequency was not built.
- skipped epilepsy_types.txt: 96 nonempty lines, 12% longer than a term, 0 indented parent-child pairs. The file is a prose extract, not a type list. No classification labels were guessed.
- skipped seizure_types.txt: 691 nonempty lines, 14% longer than a term, 0 indented parent-child pairs. The file is a prose extract, not a type list. No classification labels were guessed.

## Leakage

Result file: `data/epi_bench/layer_a/LEAKAGE_CHECK.txt`.

```
result: PASS
rows_checked: 4897
source_ids_checked: 3891
source_ids_in_more_than_one_split: 0
semio2brain_articles_checked: 303
semio2brain_articles_in_more_than_one_split: 0
rows_by_split:
  test: 499
  dev: 400
  train: 3998
No source_id appears in more than one split.
No Semio2Brain article appears in more than one split.

semio2brain_rows_by_split_and_top_level_stratum:
  test	5	CING+FL
  test	121	FL
  test	3	FL+PL
  test	2	FP
  test	17	Hypothalamus
  test	12	INSULA
  test	3	OL
  test	1	OL+TL
  test	10	PL
  test	1	Perisylvian
  test	117	TL
  test	7	TPO Junction
  dev	21	FL
  dev	1	FT
  dev	19	INSULA
  dev	17	PL
  dev	3	PO+TL
  dev	136	TL
  dev	3	TPO Junction
  train	50	CING
  train	1	CING+FL
  train	9	Cerebellum
  train	532	FL
  train	21	FL+PL
  train	46	FL+TL
  train	4	FT+TO
  train	5	FTP
  train	17	Hypothalamus
  train	25	INSULA
  train	77	OL
  train	12	OL+PL
  train	5	OL+TL
  train	74	PL
  train	5	PO
  train	1	Reported Localisation
  train	1110	TL
  train	4	TPO Junction
```

## Hash

Hash file: `data/epi_bench/layer_a/HASHES.txt`.

It covers the JSONL files in `data/epi_bench/layer_a/` (the test split). Those files were not modified after the hash was written.

`data/epi_bench/layer_b/` was left empty. No file was written there.

These labels are inherited from the public sources and have not been reviewed by an epileptologist.
