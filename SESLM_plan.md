# SESLM plan

The work that can start now is in [SESLM_public_plan.md](SESLM_public_plan.md). This file is the full program, including later phases that need an epileptologist or a data-use agreement. The public plan has the current decisions: Qwen3 at 0.6B, 1.7B, 4B, and 8B; v1 hash left untouched; v2 training on Semio2Brain region names, the Swansea 200 letters, and SZFreqExtract train. Where a step below still says “choose a model family” or gives the old v1 caps as the training mix, follow the public plan.

This is the specialist epilepsy small language model project, not the reduced first cycle in `EXECUTION.md`. Figures, mixtures, and ratings are the notes’ proposals. Lines marked checked later are verification notes, not part of the original plan.

This project is the specialist model only. MedAI, LEO, and Diraflow are built elsewhere and are out of scope here. The chat notes still mention them; that record is in `notes/` and is not the work plan.

The goal is a method for training small, deeply specialized medical language models, using curriculum learning, ontologies, continual learning, and distillation. Epilepsy is the first testbed. The method should be able to move to other diseases.

## Program phases

Durations come from the notes. Phases 1 and 2 overlap. Training stages 00–07 are the curriculum inside Phase 4. They are not separate program phases.

| Phase | Name | What is built | Notes’ duration | Done when |
|---|---|---|---|---|
| 0 | Decisions | EpSO versus EPIO-only, license log, IRB path for any institutional text, epileptologist for the label guide | Days to a few weeks | A file cannot enter training without a license row, and institutional text has an approval route |
| 1 | EpiKnowledge | Ontologies, ILAE classification, public terminology, 10–50M tokens of epilepsy literature, provenance | 1–2 months | Every concept the tasks need has a stable id and a source |
| 2 | EpiInstruct and EpiBench | Instruction rows from the ontology, Semio2Brain, and synthetic letters, growing from a few thousand toward the 100,000-example mix. Bench frozen and hashed before any training | 2–4 months | Train, dev, and test are split by article, patient, or letter, and the trainer cannot read the bench |
| 3 | Baselines | Untuned 0.5B, 1–1.5B, 3B, and 7–8B models, plus one prompted larger model, scored on EpiBench | Weeks of GPU time | There is a floor on every competency the bench contains |
| 4 | EpiSpecialist | QLoRA arms A–H on the curriculum below. Score old and new competencies after every stage | 3–6 months | Size, curriculum, forgetting, ontology, adapters, and distillation have been compared on the same bench |
| 5 | Adaptive specialization | Find weak competencies, add targeted examples, replay earlier ones, re-score. The test set stays untouched | After Phase 4 | A second round improves a weak module without wiping a strong one |
| 6 | Multimodal | MRI and EEG encoders, then alignment to the language model. Until then the model reads reports, not voxels or signals | After the text competencies | A finding in an image or signal can be joined to the same concept id as the report |
| 7 | Next disease and papers | Same method on another disease. Manuscripts from Phases 2–6 | After epilepsy numbers are real | A second disease uses the method, not the epilepsy weights |

Phases 6 and 7 wait for measured text results and for paired reports or signal labels. Patient-record systems are not part of any phase.

### Phase 4 curriculum

Inside EpiSpecialist, training follows the notes’ stages. Each module is practiced from recognition up through longitudinal reasoning. Integrated cases come last.

| Stage | Content |
|---|---|
| 00 | Use the existing pretrained checkpoint |
| 01 | Neuroanatomy, neurophysiology, genetics, pharmacology |
| 02 | Etiology, pathophysiology, classification, syndromes |
| 03 | Semiology, localization, differential diagnosis |
| 04 | EEG, MRI, PET, SPECT, and neuropsychology reports |
| 05 | Medication, surgery, ablation, neurostimulation |
| 06 | Progression, treatment response, outcomes |
| 07 | Concordant and discordant cases, rare syndromes, missing data, non-epileptic events, revised diagnoses, ambiguous outcomes, and abstention |

Arms compared on that curriculum, same token budget and same bench: A no adaptation, B shuffled mixture, C sequential topics, D curriculum with replay, E ontology-guided curriculum, F separate LoRA adapters, G distillation, H distillation plus the ontology curriculum.

### What each phase is allowed to claim

| Through phase | Claim that is in bounds |
|---|---|
| 2 | A dataset and a benchmark exist |
| 3 | Where current models already fail |
| 4 | Whether curriculum, size, ontology, adapters, or distillation change epilepsy text competencies |
| 5 | A weak competency can be repaired without erasing a strong one |
| 6 | Text, imaging, and EEG can share a representation |
| 7 | The training method survives a second disease |

No phase claims a model that diagnoses, chooses a drug, or decides on surgery.

## Steps inside each phase

### Phase 0 — Decisions

1. Create `data/licenses/`, `data/epio/`, `data/semio2brain/`, `data/synthetic_letters/`, `data/epi_instruct/`, `data/epi_bench/`, and `src/`.
2. Open `data/licenses/LOG.md` with one row per file: path, URL, version, license, training allowed, redistribution allowed, date checked.
3. Decide EpSO or EPIO-only. EpSO is non-commercial and share-alike. Record the decision in the log before any download.
4. Write the institutional-text rule: no URMC notes, and no IDEAS fields beyond the public tables, until there is an IRB or data-use approval.
5. Name the epileptologist who will review the label guide and a sample of errors. Ontology and Semio2Brain baselines may be computed before that review. Claims of clinical competence may not.
6. Choose one research-usable model family for the 0.5B, 1–1.5B, 3B, and 7–8B checkpoints. The family stays fixed across sizes.

Done when the log exists, the EpSO decision is written, and the folder layout is in place.

### Phase 1 — EpiKnowledge

1. Point `data/epio/` at the local OWL (`Documents/med42_service/.cache/epio/epio.owl`). Log CC BY 4.0 and the 1,916 parsed classes.
2. Download HPO, Mondo, and Uberon. Log each release. Add Orphanet only for syndrome names the ILAE list does not already cover.
3. Save the public ILAE seizure-type and epilepsy-type documents that will define class labels. Do not scrape paywalled guidelines.
4. Download Semio2Brain v1.2.3 from Zenodo. Confirm the article id, semiology text, localization, and laterality columns. Keep the article id on every row.
5. Clone the synthetic seizure-frequency letters. Confirm they are adult letters and record that repository’s license. The authors’ 300 real test letters are not in the repo and are not downloaded.
6. Download EpSO only if step 3 of Phase 0 allowed it.
7. Build a concept table: id, label, parent, synonyms, source, source version. This is the id space later tasks must use.
8. Start the literature corpus from open full text only. Deduplicate, count tokens, and stop in the 10–50 million token band. This corpus is for optional continued pretraining. It is not the instruction set.
9. Write a one-page field note per source: which columns exist, which are missing, and which tasks that source can support.

Done when every file has a license row and every task concept points at a row in the concept table.

### Phase 2 — EpiInstruct and EpiBench

1. Freeze the JSON schema: `task`, `source`, `source_id`, `input`, `target`, `split`. Semiology targets include `certainty`. Frequency targets use seizures per month, plus explicit unknown and absent.
2. Write the label guide: ILAE classes, parent–child credit, which localizing phrases are only suggestive, and the abstention string.
3. Convert ontology rows into parent, synonym, and definition items.
4. Convert Semio2Brain rows into normalization and localization items. Do not turn a literature association into a confirmed zone.
5. Convert ILAE examples into seizure-type and epilepsy-type items.
6. Convert synthetic letters into frequency items. Keep their evidence span when the repo provides one.
7. Assign splits before writing files. Stratify by localization and by frequency bucket. Put every Semio2Brain article entirely in train, dev, or test.
8. Write EpiBench first, at the v1 counts: ontology 200, semiology 300, classification 200, frequency 300. Hash the directory. Training code may not read it.
9. Write train and dev after the hash: ontology 2,000 / 200, semiology 2,000 / 200, classification 1,000 / 150, frequency 3,000 / 300.
10. Run a leakage script: no shared article, patient, or letter id across splits. Store the script output next to the hash.
11. Ask the epileptologist to accept the label guide. Grow toward the 100,000-example mix only after a learning curve on this v1 set.

Done when the hash and the leakage check are stored, and train does not contain a test id.

### Phase 3 — Baselines

1. Download the four instruct checkpoints chosen in Phase 0. Record hashes and licenses.
2. Freeze the prompt template. The same template is used for every size and every later arm.
3. Implement scoring: exact match or set F1, hierarchical localization credit, abstention rate, unsupported claims.
4. Run each checkpoint with no weight update on EpiBench.
5. Run one prompted 7–8B model, also with no weight update, as the floor specialization has to beat.
6. Write the results table: task, model, size, each metric. This table is the floor for Phase 4.

Done when every size has a row on every v1 task and the prompted model has a row beside them.

### Phase 4 — EpiSpecialist

1. Implement QLoRA. Log rank, learning rate, tokens seen, and GPU-hours. Loss is cross-entropy on the target JSON. Leave the base weights frozen: `W + BA`.
2. Arm A is the Phase 3 table. Do not retrain it.
3. Arm B, shuffled mixture, at about 1.5B and 7–8B.
4. Arm D, the same examples in curriculum order with replay, at the same two sizes. Keep a shrinking share of earlier topics as new topics enter.
5. After every stage, score every competency, including competencies that stage did not train. That difference is the forgetting measurement.
6. Add 0.5B and 3B only after those four runs finish and the eval script has not changed.
7. Arm C, sequential topics with no replay, as the forgetting control.
8. Arm E, the same curriculum with ontology parents available as training targets.
9. Arm F, one LoRA adapter per competency on a frozen base, plus a fixed router for the integrated stage.
10. Arm G, distillation: the teacher drafts only on train inputs, a sample is checked, then the student is trained on the checked drafts.
11. Arm H, distillation plus the ontology curriculum, only if G is worth explaining.
12. Optional continued pretraining on the Phase 1 corpus is a separate ablation. It is not the default, and its learning rate is logged.

Stage order inside arms C, D, and E:

| Stage | Train on |
|---|---|
| 00 | No update. The Phase 3 checkpoint |
| 01 | Neuroanatomy, neurophysiology, genetics, pharmacology |
| 02 | Etiology, classification, syndromes |
| 03 | Semiology and localization |
| 04 | EEG, MRI, PET, SPECT, and neuropsychology report text |
| 05 | Medication, surgery, ablation, neurostimulation |
| 06 | Progression, treatment response, outcomes |
| 07 | Integrated cases, including discordant findings, missing data, non-epileptic events, and abstention |

Done when arms A–D have a size curve and a forgetting curve on the unchanged bench. E–H are done when each has the same metrics, or when a written stop reason says the earlier arms made that arm unnecessary.

### Phase 5 — Adaptive specialization

1. Read the Phase 4 competency matrix. List cells that stayed weak. Choose the next examples from the train and dev pools only.
2. Add targeted train rows for those cells. Keep a replay sample of the competencies that were already strong.
3. Fine-tune from the Phase 4 checkpoint that is being repaired. Do not start over from the base unless that checkpoint is the one that failed.
4. Score EpiBench again. Do not add, delete, or edit bench items to chase the new score.
5. Stop the round if the weak cell does not move, or if a previously strong cell drops past an agreed margin.
6. Record tokens and GPU-hours for the round next to the Phase 4 rows.

Done when one weak competency improves on the original bench and the previously strong competencies are still in the table.

### Phase 6 — Multimodal

1. Inventory text that can pair with an image or a signal: public IDEAS tables that include resection location or histopathology, and any report text already licensed. Voxel files alone are not instruction rows.
2. Keep report interpretation in the Phase 4 text model until a pair exists.
3. For EEG, register for TUH or another licensed corpus only when the text competencies are already measured. Train a signal encoder separately. Map its labels onto the Phase 1 concept ids.
4. For MRI, use a licensed cohort with a structured finding or a report. Train the encoder on those pairs. Do not ask the language model to invent a volume from pixels.
5. Align encoder outputs to the same concept ids the text model uses.
6. Score agreement between the encoder label and the report label. That score is not a diagnosis and not a surgical recommendation.

Done when one imaging task and one EEG task report concept agreement against the text concept table, on a split that was frozen before encoder training.

### Phase 7 — Next disease and papers

1. Write the epilepsy papers from frozen tables only: EpiBench, the size curve, curriculum versus shuffle, continual specialization, distillation if it was run, and the multimodal agreement if Phase 6 finished.
2. Choose a second disease only after those epilepsy numbers exist.
3. Repeat Phases 1–4 for that disease: its own ontology, instructions, bench, and baselines. Do not initialize it from the epilepsy adapters.
4. Compare the second disease’s curriculum-versus-shuffle result with the epilepsy result. The method transferred if the same training comparison holds, not if the epilepsy weights were reused.

Done when the epilepsy papers cite the hashed bench, and the second disease has its own bench and its own size curve.

## 1. Systems

| System | Job | Question |
|---|---|---|
| EpiKnowledge | Ontology, terminology, literature, guidelines | What must a specialist know? |
| EpiInstruct | Provenance-labeled training tasks | How does the specialist learn? |
| EpiBench | Frozen competency tests, kept separate from training | How is competence measured? |
| EpiSpecialist (SESLM) | Small disease model, about 0.5B–8B | What does the machine know, and can it apply it? |

Knowledge and instructions feed the model. EpiBench scores it and is not readable by the trainer. A later disease gets its own knowledge set, instructions, and bench. The epilepsy weights are not reused as that disease’s model.

## 2. What the specialist is supposed to learn

Start from an existing pretrained model between about 0.5B and 8B. Do not train from random weights unless a later experiment gives a reason.

| Stage | Content |
|---|---|
| 00 | General language already in the checkpoint |
| 01 | Neuroanatomy, neurophysiology, genetics, pharmacology |
| 02 | Etiology, pathophysiology, classification, syndromes |
| 03 | Semiology, symptoms, localization, differential diagnosis |
| 04 | EEG, MRI, PET, SPECT, and neuropsychology reports |
| 05 | Medication, surgery, ablation, neurostimulation |
| 06 | Progression, treatment response, outcomes |
| 07 | Integrated cases, contradictory evidence, uncertainty |

Twelve modules sit inside those stages: neuroanatomy, neurophysiology, etiology, classification, semiology, syndromes, EEG, neuroimaging, pharmacology, genetics, interventions, outcomes.

Each module is taught at seven levels of difficulty:

1. Recognition
2. Relationships
3. Classification
4. Extraction from a narrative
5. Evidence integration across semiology, MRI, and EEG
6. Uncertainty, alternatives, and missing evidence
7. Longitudinal change

Integrated cases, required before anyone calls the model a specialist: concordant findings, discordant findings, rare syndromes, missing data, non-epileptic events, diagnoses that were later revised, and ambiguous treatment histories. The model is supposed to abstain when the evidence is not enough.

Knowledge and competency are both required. Continued pretraining supplies domain language. Supervised fine-tuning teaches the tasks. A model can know what hippocampal sclerosis is and still fail to extract it from a letter.

## 3. How it would be trained

Compare these, on a matched token budget, starting checkpoint, and test set. Do not assume one winner.

| Arm | Strategy |
|---|---|
| A | Pretrained model, no adaptation |
| B | Shuffled multi-task fine-tuning |
| C | Sequential topics, no replay |
| D | Curriculum with replay of earlier topics |
| E | Ontology-guided curriculum |
| F | One frozen base, separate LoRA adapters per competency, plus a router |
| G | Distillation from a stronger teacher |
| H | Distillation plus the ontology-guided curriculum |

Illustrative replay mixture for a single integrated model, not an optimized schedule: stage 1 is foundations only; later stages keep a shrinking share of foundations, etiology, semiology, and diagnostics while integrated cases rise toward about half the batch. If earlier scores fall, change the mixture, replay more, or keep the adapters separate.

Parameter-efficient updates from the start:

W_specialist = W_base + BA

with W_base frozen. Optional later loss, not the first objective:

L_total = L_language + α L_ontology + β L_classification + γ L_retention

Ontology used in five ways: turn relations into text, generate questions, normalize phrases to concepts, shape embeddings, and constrain or check outputs. The ontology also stays in a database so the small model does not have to memorize every axiom.

Adaptive loop, after the fixed curriculum exists: evaluate, find the weak competency, add targeted examples, fine-tune with replay, evaluate again on a test set that this loop never touches.

Distillation pipeline the notes prefer: small pretrained model, optional epilepsy continued pretraining, teacher drafts on trusted sources, experts check a sample, then supervised fine-tuning and an independent eval. Teacher answers are not automatically true.

Size hypotheses to test, not thresholds to adopt: about 500M for terminology, 1B for medication or phenotype extraction, 3B for detailed phenotyping or longitudinal summary, 8B for multi-evidence synthesis, and a larger model for unfamiliar reasoning. Report performance against parameter count, tokens, forgetting, unsupported claims, and GPU-hours.

## 4. Data program

Four data types, kept distinct: knowledge text, instruction tasks, real clinical data, and multimodal data.

Public material is enough to begin. It is not enough to claim an AI epileptologist.

| Band in the notes | Competencies |
|---|---|
| Strong | Terminology, neuroanatomy, EEG signals, genetic associations, classification, semiology, localization, pharmacological knowledge |
| Moderate | Syndromes, MRI, clinical phenotype extraction |
| Limited or scarce | Medication response, differential diagnosis, presurgical reasoning, longitudinal disease, integrated multimodal reasoning |

Build EpiInstruct toward the notes’ 100,000-example target only after learning curves on a few thousand. The target mix:

| Module | Examples |
|---|---|
| Neuroanatomy and physiology | 10,000 |
| Etiology and pathophysiology | 10,000 |
| Seizure classification | 5,000 |
| Semiology and localization | 10,000 |
| Syndromes | 5,000 |
| EEG reports | 10,000 |
| MRI reports | 10,000 |
| Genetics | 5,000 |
| Pharmacology | 10,000 |
| Phenotype extraction | 15,000 |
| Longitudinal reasoning | 5,000 |
| Presurgical synthesis | 3,000 |
| Integrated reasoning and uncertainty | 2,000 |

At 500 tokens an example and 3 epochs, that is about 150 million tokens processed. The notes call that realistic for QLoRA and far too small to pretrain a general model.

Sources the notes name, by role:

- Knowledge now: EPIO (already local, CC BY 4.0), HPO, Mondo, Orphanet, Uberon, ILAE text, NINDS common data elements. EpSO only if non-commercial share-alike is acceptable.
- Semiology now: Semio2Brain, 4,643 literature patients, 309 articles, 11,230 localization points. Associations stay probabilistic.
- Frequency now: about 15,099 public synthetic adult letters. Real King’s letters are not public.
- Phenotyping baselines: Penn released model weights. The notes themselves are private.
- Imaging already local, text still missing: IDEAS (442 surgical cases in the public description) and MELD. Bonn and EPISURG are additional MRI sets. Raw volumes are not instruction rows until findings or reports are paired.
- Signals later: TUH, CHB-MIT, Siena, SeizeIT1, and intracranial EEG with multi-expert annotations. A text model reads reports. Raw EEG needs an encoder.
- Genetics later: Epi25 public summaries, ClinVar, GeneReviews. Individual genotypes and “which variant matters today” stay behind controlled access and a knowledge-graph lookup.
- Drugs as knowledge: DailyMed, RxNorm, DrugBank subject to its license, ClinicalTrials.gov, OpenFDA, ILAE and AES guidance. Patient-level response is not in those sources.
- Longitudinal later: Human Epilepsy Project and Seizure Tracker, by application. Diaries and clinician-verified records stay separate.
- Closest specialist prior: EpiSemoLLM. Checked later: medRxiv 2024, Mistral-7B, 865 pairs from 189 papers. The notes’ larger cohort figures are not the preprint. Patient-level rows are not a public download.

A joined patient corpus, with history, medications, imaging, EEG, surgery, and outcome on the same people, is not built here. If another project later releases an authorized export, it can become a new data version. Training and test cohorts stay split. Model output does not become the label.

## 5. Order of work

Durations overlap. They assume engineering time plus an epileptologist for the label guide and the error sample. All of the effort in this project goes to the phases above.

| Phase | Work | Notes’ duration | Depends on |
|---|---|---|---|
| 0–1 | License log, EpSO decision, ontologies, ILAE, literature corpus | 1–2 months | Phase 0 decision |
| 2 | EpiInstruct from ontology, Semio2Brain, and synthetic letters. EpiBench frozen in the same conversion | 2–4 months | Phase 1 |
| 3 | Untuned baselines at 0.5B, 1–1.5B, 3B, and 7–8B, plus one prompted larger model | Weeks of GPU time | Frozen bench |
| 4 | Arms A–D, then E–H: QLoRA, curriculum, ontology, adapters, distillation | 3–6 months | Baselines |
| 5 | Adaptive training: mine failed competencies, replay, re-score on the untouched test | After arm D or E | A stable eval |
| 6 | MRI and EEG encoders aligned to the language model | After text competencies | Paired reports or structured findings, signal labels |
| 7 | Second disease, using the same method, and the papers from Phases 2–6 | After epilepsy results are real | The method, not the epilepsy weights |

Resource envelope for the specialist experiments, combined from the two tables in the notes: students at 0.5B, 1–1.5B, 3B, and 7–8B; one or two teacher models; 10–50 million domain tokens; 5,000–20,000 verified instructions growing toward the 100,000-example mix; 500–1,000 expert-annotated clinical examples; 300–1,000 independent test cases; 1–2 GPUs with 24–80 GB; about 100–500 GPU-hours for a first suite, more if runs are repeated and externally validated. The notes expect annotation, not GPUs, to be the bottleneck.

Every stage of training is scored on old and new competencies. Publish the competency matrix, not one final accuracy.

## 6. Evaluation

EpiBench is separate from the trainer. For each competency: exact or set match on normalized concepts, hierarchical credit for localization, abstention, unsupported claims, forgetting, forward transfer, tokens per point of gain, and cost per inference. An epileptologist reviews the guide and the errors. Any real letter in the test set needs human adjudication. Ontology questions do not each need double labels.

External tests the notes want once the method works: another site’s notes, another disease, and a comparison against prompted general models and against EpiSemoLLM on semiology localization.

## 7. Papers the notes would aim at

| Manuscript | Claim |
|---|---|
| EpiBench | A competency benchmark for epilepsy language models |
| How Small Can a Medical Specialist Be? | Size versus competency under one training budget |
| Ontology-Guided Curriculum Learning | Structured training versus a shuffled mixture |
| Continual Specialization | Learning a new competency without losing the old ones |
| EpiDistill | What small students keep from a checked teacher |
| Multimodal evidence in precision epilepsy | Clinical text, MRI, and EEG reports joined by concept id |

Venues named: ICLR, NeurIPS, ICML for a method that transfers across diseases; ACL, EMNLP, BioNLP for the language work; MLHC and CHIL for clinical methods; npj Digital Medicine for validation; Journal of Biomedical Informatics for the ontology; Epilepsia for phenotyping; Brain Communications for multimodal neurology.

A paper that only fine-tunes on epilepsy documents is, in the notes, not enough for a major general conference.

## 8. Governance that applies to every wave

- License row before a file is trained on. EPIO is CC BY 4.0. EpSO is non-commercial share-alike.
- No URMC notes, and no IDEAS fields beyond the public release, without IRB or a data-use agreement.
- No chart text, MRNs, or DICOM headers sent to a cloud model.
- Split by article, patient, or letter. The adaptive loop and the trainer never see the test ids.
- Epileptologist time is a required resource, not a review pasted on at the end.
- SESLM does not diagnose, dose, or decide surgery. It answers competency tasks and abstains when the evidence is insufficient.

## 9. Pieces that can be chosen separately

The notes keep these in one program. They can still be started, staffed, and stopped on their own. Choosing comes after this plan, not inside it.

| Piece | Stands alone if we stop there |
|---|---|
| EpiKnowledge | A citable epilepsy ontology bundle and corpus |
| EpiInstruct and EpiBench | A dataset and a benchmark, even if a general model later wins |
| Size sweep on four text tasks | The “how small” paper, without the full curriculum |
| Curriculum versus shuffle | The training-method paper |
| Adapters | Modular specialists without one shared curriculum |
| Distillation | A student–teacher paper |
| Multimodal encoders | MRI and EEG models the language model can later read |
| Second disease | Only after the epilepsy method is measured |
