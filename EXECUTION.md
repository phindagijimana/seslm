# SESLM execution plan

The current operating plan is `SESLM_public_plan.md`. This file is the earlier first-cycle sketch. Follow the public plan for the model family, the v1 hash, and the v2 letter and frequency sets.

Operate from `REQUIREMENTS.md` for the checked requirements. Build four artifacts in order: EpiKnowledge, EpiInstruct, EpiBench, then EpiSpecialist. Training starts only after the test split is frozen and every training file has a license row.

Epilepsy text competencies for this cycle: ontology mapping, semiology and localization, seizure classification, seizure-frequency extraction. Imaging, raw EEG, URMC notes, presurgical reasoning, and medication-response prediction wait.

## Gates

| Gate | Must be true | Who decides |
|---|---|---|
| G0 | EpSO is in, or the project uses EPIO only | Project owner. EpSO is non-commercial share-alike |
| G1 | License log exists for every file under `data/` | Engineering, before conversion |
| G2 | EpiBench is written once and training code cannot read it except through the eval script | Engineering |
| G3 | Untuned baselines are logged for every size on that frozen split | Engineering |
| G4 | An epileptologist has accepted the label guide before any claim about clinical competence | Epileptologist. Ontology and Semio2Brain baselines can be computed before this |
| G5 | IRB or data-use approval | Required only when URMC text or non-public IDEAS fields are added |

## Phase 0 — Skeleton (2–3 days)

Create the layout in `REQUIREMENTS.md` section 8. Add `data/licenses/LOG.md` with columns: file, URL, version, license, training allowed, redistribution allowed, date checked.

Done when the empty directories exist and G0 is recorded in the log.

## Phase 1 — EpiKnowledge (1–2 weeks)

Bring public sources onto disk. Do not generate instructions yet.

| Source | Action |
|---|---|
| EPIO | Point `data/epio/` at the existing OWL. Record CC BY 4.0 |
| HPO | Download the release used for phenotype labels |
| ILAE seizure and epilepsy classification | Save the public documents that will define class labels |
| Semio2Brain v1.2.3 | Download from Zenodo. Keep the article id on every row |
| Synthetic frequency letters | Clone the Epilepsy-Lab repo. Adult letters only |
| EpSO | Download only if G0 says yes |

Done when each source has a license row and a short note of what fields it actually contains.

## Phase 2 — EpiInstruct and EpiBench (2–3 weeks)

Convert rows to the JSON schema in `REQUIREMENTS.md` section 4.4. Counts for the first run:

| Task | Train | Dev | Test |
|---|---|---|---|
| Ontology parent and mapping | 2,000 | 200 | 200 |
| Semiology and localization | 2,000 | 200 | 300 |
| Classification | 1,000 | 150 | 200 |
| Seizure frequency | 3,000 | 300 | 300 |

Rules while converting:

- Stratify localization and frequency bucket.
- Keep every Semio2Brain article entirely in train, dev, or test.
- Keep certainty on semiology targets. These are published associations, not confirmed zones for a new patient.
- Frequency test stays synthetic until a locally checked letter set exists.
- Write EpiBench first, hash it, then write the train and dev files.

Done when G2 is true: a script prints split counts, leakage checks pass, and the bench hash is stored.

## Phase 3 — Untuned baselines (about 1 week of GPU time)

Score instruct checkpoints at about 0.5B, 1–1.5B, 3B, and 7–8B from one research-usable family, with no weight update. Also score one prompted 7–8B run in the style of the Penn phenotyping paper.

Done when G3 is a table: task, model size, exact match or set F1, hierarchical localization credit, abstention rate, unsupported-claim rate.

This table is the floor. Later training has to clear it.

## Phase 4 — First training sweep (2–4 weeks)

QLoRA only. The locked recipe, including rank 16, alpha 32, and the 1.7B dev check of learning rates `1e-4` and `2e-4`, is in `SESLM_public_plan.md`. Log rank, learning rate, tokens seen, and GPU-hours. Loss is cross-entropy on the target JSON.

Order:

1. Shuffled mixture at about 1.5B and 7–8B.
2. Same data, curriculum with replay, same two sizes.
3. Other sizes only if those four runs finish and the eval script is stable.

After each stage, score every competency, including the ones not in that stage. That is the forgetting measurement.

Done when both arms have a size curve and a forgetting curve on the frozen bench.

## Phase 5 — Second wave (after Phase 4)

Only if Phase 4 shows a real gap worth explaining.

- Separate LoRA adapters per competency.
- Distillation from a checked teacher onto the small student.
- Epileptologist review of the error sample (G4), if it is not already done.
- A methods note: size versus competency, curriculum versus shuffle, tokens and GPU-hours.

URMC text, IDEAS report fields, EEG encoders, and longitudinal tasks open only behind G5, as a new data version. They do not get mixed into EpiBench v0.

## What can run without waiting

Engineering can complete Phases 0–3 from public files. G0 is the only early decision. G4 is required before writing that the model has specialist clinical competence. G5 is required before any institutional note.

## What “finished” means for this cycle

A frozen bench, untuned baselines, and two QLoRA arms at two sizes, with forgetting measured. It does not mean a general epilepsy reasoner. MedAI, LEO, and Diraflow are out of scope for this project.
