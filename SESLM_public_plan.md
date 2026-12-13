# SESLM public-first plan

This is the work that can start with public files and source labels. No epileptologist and no data-use agreement are required to start, and none are required to finish Phases 0–5.

An epileptologist is required before any claim that the model has clinical competence, before any real clinic letter enters the bench, and before we write clinical edge rules that the source files do not already contain. A signed agreement is required only when a later phase adds TUH, the full MELD cohort, individual-level Epi25, the Human Epilepsy Project, Seizure Tracker, DrugBank, URMC text, or PROPHET. Those files are not a start gate. The first experiment is the public v2 hash.

MedAI, LEO, and Diraflow stay out of scope. The long program remains in `SESLM_plan.md`. Where that file still lists an open model family or the old task mix, this file wins.

The study note for one training step, the experiment arms, and the label rules is `FUNDAMENTALS.md`. The Phase 1 concept table can be built while that note is learned. QLoRA starts after the NumPy step in that file can be recomputed.

Labels in this plan are inherited. Semio2Brain supplies the region columns its authors already filled. The Swansea letters supply the diagnosis, seizure type, drug, investigation, frequency, and cause spans their annotators marked. EPIO and HPO supply parents and synonyms. We convert those fields. We do not decide a new diagnosis. SZFreqExtract is not in v2: its repository names no license.

## Where the work stands

Recorded 2026-12-12. `python3 src/check_ready.py` prints the gates. `python3 src/prepare_v2.py` rebuilds v2 only with `--force` and does not touch v1. `python3 src/score_v2.py --check-gold --split dev` scores the gold rows against themselves.

| Phase | State | What has to be true first |
|---|---|---|
| 0 Decisions | Done | Nothing |
| 1 Public knowledge | Sufficient for the current tasks | Nothing further. Leftover downloads are not a start gate |
| 2 Source-label instructions | Done. v2 hash is `data/epi_bench/layer_a_v2/HASHES.txt`. v1 was not rewritten | Nothing |
| 3 Baselines | Done. Frozen prompt `schema_vocab`. Test rows are in `results/phase3/TABLE.md` | Nothing |
| 4 QLoRA | Learning-rate pair running at 1.7B. Arm B at 8B and arm D at 1.7B start when the rate is frozen | The pair must finish. Arm C and Phase 5 wait for A–D |
| 5 Repair | Waiting | Phase 4 |
| Signals and images | Later | A finished Phase 4 text result. The public sets need no agreement |
| Special access | Later | A signed agreement for that one corpus. Not required to start |
| Epileptologist | Later | A named epileptologist. Not required to start |

## Decision recorded 2026-12-12

Train one family, Qwen3, with thinking turned off. The four checkpoints are already on disk under `models/`, Apache 2.0:

| Role | Checkpoint | Weights |
|---|---|---|
| Smallest size | `models/Qwen3-0.6B` | 1.50 GB |
| First training size | `models/Qwen3-1.7B` | 4.06 GB |
| Middle size, after the first runs | `models/Qwen3-4B` | 8.04 GB |
| Top of the curve | `models/Qwen3-8B` | 16.38 GB |

The comparison is these four models before any weight update, then the same models after QLoRA. Med42 and BioMistral stay off the size curve. The login node has no GPU. Phase 3 ran on the SLURM interactive partition. Phase 4 still needs a GPU job there.

The training mixture is the v2 rows already written:

| Piece | Rows, train / dev / test | Job |
|---|---|---|
| Semio2Brain region names | 1,998 / 200 / 299 | Localization. Score the set of region column names |
| Swansea diagnosis, seizure category, and cause | 125 / 35 / 29 | Letter extraction. 28 letters contain a cause span |
| Swansea investigations | 73 / 19 / 16 | Letter extraction. EEG and MRI pixels stay out |
| Swansea prescriptions | 112 / 28 / 26 | Drug name, dose, unit, and frequency. No patient-level response |
| Swansea seizure frequency | 96 / 24 / 22 | Frequency fields inside the letter |
| Ontology parents | 1,135 / 129 / 130 | Parent ids |
| Ontology synonyms | 865 / 71 / 70 | Synonym strings. Native EPIO synonyms are 54 / 12 / 12 |

The 200 Swansea letters are split 130 / 38 / 32. A whole letter stays in one split. Three letters have no scored span and have no instruction row. Ontology is an auxiliary task inside this same mixture. EEG corpora, seizure video, the EpiSemoLLM pairs, and the King's College letters stay out. The King's repo is cloned and still has no letter files. Replay is a slice of these epilepsy tasks, not a general medical exam mix.

## Two benches

| Layer | When it is built | Who supplies the label |
|---|---|---|
| A | Phases 2–5 | The public source file |
| B | Epileptologist phase | An epileptologist, on a sample and on any future real letters |

Write Layer A first and hash it. Leave Layer B as an empty directory. Training never reads either layer except through the scoring script. A clinician who joins later adds Layer B and does not rebuild Layer A.

## Phase 0 — Decisions

Done. The decisions below are made.

1. Create `data/licenses/`, `data/epio/`, `data/semio2brain/`, `data/synthetic_letters/`, `data/epi_instruct/`, `data/epi_bench/layer_a/`, `data/epi_bench/layer_b/`, and `src/`.
2. Open `data/licenses/LOG.md`: path, URL, version, license, training allowed, redistribution allowed, date checked.
3. EPIO only. EpSO is not downloaded. Its license is CC BY-NC-SA.
4. Two deferred gates are in the log: no institutional text without IRB or a data-use approval, and no clinical-competence claim without an epileptologist. Layer B stays empty.
5. The model family is Qwen3, sizes 0.6B, 1.7B, 4B, and 8B, Apache 2.0, already under `models/`.

Done when the log, the EpSO decision, the model-family decision, and the empty Layer B directory exist. Those files exist. Add a license row for each new v2 file before converting it.

## Phase 1 — Public knowledge

Done for the tasks Phase 2 trains. Further downloads are allowed and are not required before Phase 3.

| Source | Action |
|---|---|
| EPIO | Point `data/epio/` at `Documents/med42_service/.cache/epio/epio.owl`. Log CC BY 4.0 |
| HPO, Mondo, Uberon | Download the releases. Add Orphanet only for syndrome names the ILAE list does not cover |
| ILAE | Save the public seizure-type and epilepsy-type pages. Do not scrape member-only guidelines |
| Semio2Brain v1.2.3 | Download from Zenodo. Keep the article id on every row |
| Synthetic letters | The Epilepsy-Lab repo is cloned and has no letter files. Frequency in v2 comes from the Swansea letters |
| EpSO | Download only if Phase 0 allowed it |
| Epi25 summaries | Download gene- and variant-level tables from https://epi25.broadinstitute.org/. Aggregated statistics only |
| ClinVar, GeneReviews | Public pages or dumps for gene–disease knowledge |
| DailyMed, RxNorm, OpenFDA, ClinicalTrials.gov | Public drug names, labels, and trials. This is drug knowledge, not patient response |

What is on disk and used: EPIO (CC BY 4.0, license row written), HPO terms that entered the v2 ontology split, Semio2Brain v1.2.3, the Swansea 200 letters (CC BY 4.0, license row written), ILAE diagnostic-manual prose, six OpenFDA drug labels (CC0), and the Epi25 summary tables. Mondo (CC BY 4.0) and Uberon basic (CC BY 3.0) are downloaded and not converted. The ILAE files are prose, so they supply no classification pairs. The Epi25 summaries have no training grant on the download page, so they are not instruction rows. The six drug labels are reference text, not a patient-response task.

ClinVar, GeneReviews, Orphanet, and a continued-pretraining corpus of open articles are optional. They are not required to start. Continued pretraining, if it is ever run, uses open articles only, stays deduplicated, and is an ablation rather than the instruction set.

Field notes for the downloaded sources are under `data/`. The concept ids used by the current tasks are the ids inside the v2 ontology and Semio2Brain rows.

Done for the current tasks. A new source still needs a license row before it is converted.

## Phase 2 — Source-label instructions

Done. v1 is frozen. v2 is the set that training uses. `python3 src/prepare_v2.py` wrote it and refuses to overwrite `data/epi_bench/layer_a_v2/HASHES.txt` unless `--force` is passed. `--force` rebuilds v2 only.

### v1, already built, leave it

`data/epi_bench/layer_a/HASHES.txt` matches the three test files: ontology parent, ontology synonym, and semiology. The leakage check passed: no source id and no Semio2Brain article is in more than one split. Counts are ontology 2,000 / 200 / 200 and semiology 1,998 / 200 / 299. Frequency and classification are empty because the files then on disk had no labels. Do not pass `--force`. Do not edit these files.

v1 ontology is not a training set. Test was filled first, and classes with both a parent and a synonym were taken first, so native EPIO synonym rows are 0 in train, 28 in dev, and 50 in test. Half of each ontology split is HPO. A score on that test would not mean the model learned EPIO.

### v2, built, in new directories

v2 is under `data/epi_instruct_v2/` and `data/epi_bench/layer_a_v2/`. It has its own hash. v1 stays where it is. Counts and the leakage result are in `src/V2_STATUS.md`.

1. The JSON schema is `task`, `source`, `source_id`, `input`, `target`, `split`.
2. Semio2Brain is the localization task. The scored target is the set of region column names. Reported Localisation prose is kept and is not an exact-match field. The certainty sentence is `source association, not a confirmed zone for a new patient` and is not scored. Every row from one Reference stays in one split.
3. The Swansea 200 letters and `.ann` files are in `data/swansea/`, from [10.5281/zenodo.8381080](https://doi.org/10.5281/zenodo.8381080), CC BY 4.0. Diagnosis, seizure category (`Epilepsy`, `SingleSeizure`, `MultipleSeizures`), epilepsy cause, prescriptions, investigations, and seizure frequency are instruction rows. Whole letters are held out: 130 train, 38 dev, 32 test. Onset, age at diagnosis, patient history, and birth history remain in the `.ann` files and are not rows, because the declared score does not include them.
4. SZFreqExtract is not downloaded. The data README does not name a license. Swansea frequency is the frequency task until a license row says training is allowed. If that row is written later, train on `train_set.xlsx` and `augmented_set.xlsx` only, use their validation file as dev, and never train on `test_set.xlsx`. That addition is a new data version. It does not edit this v2 hash.
5. The ontology split puts native `fraunhofer.de` synonym rows in train (54), dev (12), and test (12). Each concept stays in one split.
6. The v2 leakage check passed: no shared article, letter, or source unit. It is stored next to the v2 hash. v1 `HASHES.txt` still matches.
7. Layer B is empty.

The ILAE text extracts stay prose. No classification pairs are guessed from them. The King's letters are added only if letter files appear in the cloned repo. The EpiSemoLLM pairs are not added. Gold-against-gold set F1 and field F1 are 1.0 on dev, which checks the scorer against these rows. It is not a model score.

## Score, declared before any model run

Training loss and the reported score are different. The loss is next-token cross-entropy on the target JSON only. The reported score is:

| Task | Score | Left out of the score |
|---|---|---|
| Semiology | Set F1 on region column names, then a macro average over the top-level lobes | The certainty sentence, and character match on Reported Localisation |
| Swansea letters | Field F1 on the annotated diagnosis, seizure type, drug, investigation, cause, and frequency values. A letter is one unit | Any field the annotation file does not mark |
| SZFreqExtract, only after a license row | The structured frequency field, on their test file only | Their test rows as training data. Until then, Swansea frequency is the frequency task |
| Ontology, v2 split only | Set F1 on parent ids, and set F1 on synonym strings | Parent-label text when the id is wrong. v1 ontology test |

Dev chooses the prompt. Each test hash is scored once. The same prompt is used for every Qwen3 size. Abstention is scored only where the source marks unknown or absent. v1 dropped rows with no localization, so an abstention rate on v1 semiology is not a result.

## Phase 3 — Baselines

The checkpoints are already downloaded. The login node has no GPU. The runs use the SLURM `interactive` partition (12-hour cap) on an L40S slice: `l40s.6g` for 0.6B, `l40s.12g` for 1.7B, and `l40s.24g` for 4B and 8B.

1. Freeze one prompt on v2 dev. `Qwen3-0.6B` scores two wordings, `schema` and `schema_vocab`. The wording with the higher mean of semiology set F1, Swansea field F1, parent set F1, and synonym set F1 is written to `results/phase3/PROMPT.txt`. A tie keeps `schema_vocab`. The other sizes use that file.
2. Score `Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-4B`, and `Qwen3-8B` with thinking off and no weight update. Decoding is greedy. The runner is `src/phase3_baseline.py`, launched by `src/phase3_interactive.sh`.
3. Score semiology, the Swansea held-out letters, and ontology from the v2 split. Score SZFreqExtract only when its license row exists and its test file is a separate hash.
4. Save the table: task, model, size, set F1 or field F1, and the lobe macro average for semiology. The script writes `results/phase3/TABLE.md`. Later training has to beat these rows on the same v2 hash. Each size scores the test hash once.

Done. Every size has a test row on semiology, Swansea, and both ontology tasks. Prompt `schema_vocab`. Each test hash was scored once. Thinking was off. Decoding was greedy. No weights were updated.

Test set F1 or field F1, from `results/phase3/TABLE.md`:

| Size | Semiology | Lobe macro | Swansea | Parent ids | Synonyms |
|---|---|---|---|---|---|
| 0.6B | 0.0319 | 0.1093 | 0.0000 | 0.0000 | 0.0143 |
| 1.7B | 0.0479 | 0.1461 | 0.0301 | 0.0000 | 0.0032 |
| 4B | 0.0170 | 0.0919 | 0.2149 | 0.0231 | 0.0712 |
| 8B | 0.0253 | 0.1073 | 0.2071 | 0.0154 | 0.0601 |

Later training has to beat these rows on the same v2 hash.

## Phase 4 — Training on v2

Three to six months. QLoRA only. Loss is cross-entropy on the target JSON. The base stays frozen: `W + BA`.

### One recipe, recorded 2026-12-12

The size curve and the shuffle-versus-curriculum comparison need the same settings on every run. Published epilepsy training configs are not copied as a block.

| Published run | Kept | Left behind |
|---|---|---|
| EpiSemoLLM, medRxiv 28 October 2024, Mistral-7B-Instruct-v0.3, LoRA on 765 private pairs, 100 held out | Rank 16 and alpha 32, as the starting adapter. About 2 epochs, as the starting duration on a few hundred domain pairs | Learning rate `3e-5`, sequence length 512, weight decay `0.001`. The paper does not name the adapted matrices. The pairs and the intracranial-EEG zone labels are not public |
| SZFreqExtract, npj Digital Medicine 2025 | Nothing, until a license row exists. Their published split would be kept if that row allows training | BERT token-tagging settings from the 100-trial search. Llama-2-70B LoRA at rank 64, alpha 32, learning rate `1e-3`, batch 4, and 8 epochs |

`3e-5` is a small step for a new LoRA branch on a 4-bit Qwen3. `1e-3` is high enough to destabilize the same run. Rank 64 would move a 0.6B model by a different fraction than an 8B model, so the size curve would no longer be one comparison.

The locked procedure:

1. Finish the Phase 3 table first.
2. On v2 dev, at 1.7B only, train two short runs. Learning rates `1e-4` and `2e-4`. Rank 16, alpha 32. About 2 epochs. Loss on the target JSON. Adapt `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Keep the learning rate with the higher mean of semiology set F1, Swansea field F1, parent set F1, and synonym set F1. A tie within `0.0001` keeps `1e-4`. The runner is `src/phase4_qlora.py` on an `l40s.24g` slice. The test hash is scored once, for the winning adapter only.
3. Freeze that learning rate, rank, alpha, module list, and epoch budget for 8B, then for 0.6B and 4B, and for arms B, C, and D. The 1.7B shuffled run that wins is arm B at 1.7B. It is not trained again. Arm B at 8B uses the same shuffle and a weight of 1 on every row. Arm D at 1.7B then walks ontology, diagnosis, semiology, investigations, prescriptions, and frequency. From the second stage, replay is an equal count of earlier rows. `src/phase4_continue.sh` starts those two runs when the rate file exists. Arm C and the 0.6B and 4B runs wait until A–D at 1.7B and 8B exist.
4. Set the sequence length from the v2 letters. A 512 cap fits a short semiology snippet and cuts a letter.
5. Stop from the dev score. Two epochs is the start. Matching a published epoch count is not the stopping rule.
6. Log rank, alpha, learning rate, weight decay, warmup, effective batch size, tokens, and GPU-hours. Hold the effective batch fixed across sizes. Choose it by what fits on the GPU.
7. Skip a wide hyperparameter search. It spends the dev split and makes the arms impossible to compare.

Weight decay for these runs is `0.01`. Warmup ratio is `0.03`. `B` starts at zero.

1. Arm A is the Phase 3 table.
2. Arm B, shuffled mixture of the v2 train rows, at 1.7B and 8B.
3. Arm D, the same rows in curriculum order with replay, at the same two sizes. Replay is a slice of the earlier epilepsy tasks in this mix. It is not MedQA, MedMCQA, or a general chat corpus.
4. After every stage, score every competency, including ones that stage did not train.
5. Add 0.6B and 4B only after those four runs are stable.
6. Arm C, sequential topics with no replay, is the forgetting control after arms A, B, and D exist.
7. Arms E–H in `SESLM_plan.md` wait until A–D have a size curve. A teacher may draft train inputs only. A sample of drafts is checked against the source label. Unchecked drafts never enter the test set.

Curriculum order inside arms C and D:

| Stage | Public material |
|---|---|
| 00 | No update. The Phase 3 checkpoint |
| 01 | v2 ontology, only after native EPIO synonyms are in train |
| 02 | Swansea diagnosis, seizure type, and cause |
| 03 | Semio2Brain region names |
| 04 | Swansea investigations. Skip EEG and MRI pixels |
| 05 | Swansea prescriptions. No patient-level drug response |
| 06 | Swansea frequency. SZFreqExtract train rows only after a license row, as a new data version |
| 07 | Only items the source annotations already mark as unknown, absent, or multi-label |

Optional continued pretraining on open articles is a separate ablation, not the default.

Done when arms A–D have a size curve and a forgetting curve on the unchanged v2 hash. The allowed claim is agreement with the public source labels. It is not agreement with an epileptologist.

## Phase 5 — Repair against the v2 hash

After Phase 4.

1. List weak cells from the Phase 4 matrix.
2. Add train examples from the public v2 train and dev pools only.
3. Replay the strong competencies.
4. Score the original v2 hash again. Do not add or edit test items. Do not edit v1.

Done when a weak source-label score moves and the strong scores are still in the table.

## What this public track can claim

A v2 dataset, its hash, a Qwen3 size curve, and a curriculum-versus-shuffle result on Semio2Brain region names, Swansea letter fields, and v2 ontology ids. Papers cite the v2 hash and name the source of every label. v1 remains the record of the first frozen bench. The result is agreement with those public labels. It is not ILAE classification of a new letter, not a summary of a letter, and not agreement with an epileptologist.

## Later phase — public signals and images, still no agreement

Start only after Phase 4 has a measured text result. These sources trained signal and image models. They are not instruction text for Qwen3. Still no epileptologist, because the label is the dataset’s label. The UCLA seizure-video suite is not in this phase: the videos were not released.

| Source | What is public | What the step is |
|---|---|---|
| IDEAS | T1, FLAIR, and public tables. Already on disk | Use a structured field such as resection location only where that table actually contains it. Voxels alone are not an instruction |
| Bonn presurgery MRI | OpenNeuro `ds004199`. T1, FLAIR, masks, clinical table | Pair the mask or the table with a text target. Do not invent a report |
| CHB-MIT, Siena | Open scalp EEG | Train a signal encoder separately. Map seizure labels onto the concept table. Score agreement with the recording’s seizure marks |

Score encoder–table agreement. Do not call it a diagnosis or a surgical recommendation.

## Later phase — special access

None of these is required to start or to finish Phases 0–5. Do not download one into `data/` until its agreement is in the license log. When one arrives, give it a new data version and a new split. Do not mix it into the v1 hash or the current v2 hash.

| Dataset | What it would add | Gate |
|---|---|---|
| PROPHET v1.0 | De-identified notes from six health systems, with expert labels for epilepsy and epilepsy subtype | BDSP credential and a signed data-use agreement |
| URMC notes, or IDEAS fields beyond the public tables | Local clinic text and non-public imaging-table fields | IRB or a data-use agreement |
| Penn epilepsy notes, Xie et al., JAMIA 2022 | Annotated paragraphs for seizure freedom, frequency, and date of last seizure | Not a public form. The paper says the notes cannot be shared. Access would be a collaboration |
| King's College real letters | Adult letters used to test frequency and seizure-freedom models | Institutional access. The 15,099 synthetic letters are unreleased, not agreement-gated |
| TUH EEG, including the epilepsy subset and TUSZ | Scalp EEG with seizure-event labels. TUSZ adds seizure type on the signal | Signed NEDC form. Free. No redistribution. Neurologist reports are no longer distributed |
| MELD full surface cohort | MRI surface features beyond the public template-space masks | Proposal. Non-members also sign a memorandum |
| Epi25 individual genomes | Individual exomes linked to epilepsy subtype | dbGaP `phs001489`, then AnVIL. Summary tables stay outside training until their terms allow it |
| Human Epilepsy Project | Longitudinal clinical data | Research application |
| Seizure Tracker | Patient-reported seizure records | Research request |
| DrugBank | Structured drug ingredients and interactions | Academic account and their license. Drug knowledge, not patient response |

## Later phase — epileptologist

Start this only when a named epileptologist can review the guide and a sample of errors.

1. Review the mechanical label guide and mark which Semio2Brain phrases are only suggestive beyond the source flag.
2. Adjudicate a Layer B sample. Real letters, if any agreement ever releases them, go here and nowhere else.
3. Write integrated items the sources do not already contain: discordant findings, non-epileptic events, revised diagnoses, ambiguous treatment.
4. Only then compare the model with epileptologists. Until that comparison exists, the papers stay on Layer A.

Layer A stays frozen through this phase.
