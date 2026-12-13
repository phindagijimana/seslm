# SESLM

Specialist Epilepsy Small Language Model. The question is whether, on a narrow public set, a smaller Qwen3 can match a larger Qwen3 on agreement with the source labels, and whether the order of those tasks changes that agreement.

The result is agreement with labels that already exist in public files. It is not a diagnosis, a dose, a surgical decision, or a claim that the model has clinical competence. An epileptologist is required before any of those claims. Real clinic letters are not in this repository.

## Status

Recorded while the 1.7B learning-rate pair is still training. `SESLM_public_plan.md` is the operating plan. Where `SESLM_plan.md` still names an open model family or an older task mix, the public plan wins.

| Phase | State |
|---|---|
| 0 Decisions | Done. One family: Qwen3, thinking off, 0.6B, 1.7B, 4B, and 8B. |
| 1 Public knowledge | Enough for the current tasks. |
| 2 Instruction rows | Done. The v2 hash is `data/epi_bench/layer_a_v2/HASHES.txt`. v1 was not rewritten. |
| 3 Frozen baselines | Done. Prompt `schema_vocab`. Test scores are in `results/phase3/TABLE.md`. |
| 4 QLoRA | The 1.7B pair at `1e-4` and `2e-4` chooses the learning rate on dev. Arm B at 8B and arm D at 1.7B start after that file exists. |
| 5 Repair | Waiting on Phase 4. |

On the frozen models, semiology and ontology scores are near the floor at every size. Qwen3-4B and Qwen3-8B are close to each other on the Swansea letter fields. Qwen3-1.7B is highest on region-name set F1 and also emits many region names that are not in the gold set. Later training has to beat those rows on the same v2 hash. Each test file is scored once per system.

## Read these in this order

| Document | What it answers |
|---|---|
| [SESLM_public_plan.md](SESLM_public_plan.md) | What is being run now, the mixture, the locked QLoRA recipe, and what “finished” means for Phases 0–5. |
| [concept.md](concept.md) | One training step from first principles: softmax, cross-entropy, the learning rate, AdamW, LoRA, and QLoRA. The numbers match `src/numpy_one_step.py`. |
| [FUNDAMENTALS.md](FUNDAMENTALS.md) | The same step, plus the experiment arms and the rules for epilepsy labels. |
| [src/V2_STATUS.md](src/V2_STATUS.md) | Row counts after `prepare_v2.py`. SZFreqExtract is not in v2. |
| [results/phase3/TABLE.md](results/phase3/TABLE.md) | Frozen Qwen3 scores on dev and on the test hash. |
| [data/licenses/LOG.md](data/licenses/LOG.md) | What may be trained on, and what may be redistributed. |
| [REQUIREMENTS.md](REQUIREMENTS.md) | Gates that were checked before training. |
| [EXECUTION.md](EXECUTION.md) | Phase order for the first cycle. |
| [SESLM_plan.md](SESLM_plan.md) | The longer program, including later work that needs an epileptologist or a data-use agreement. |
| [notes/README.md](notes/README.md) | Planning notes. MedAI, LEO, and Diraflow are out of scope. |

## What is in the training mixture

v2 is 5,502 rows. Train, dev, and test are 4,404 / 506 / 592. Seed `20261212`. A Swansea letter stays in one split.

| Task | Train / dev / test | Label source |
|---|---|---|
| Semio2Brain region names | 1,998 / 200 / 299 | Region columns the Semio2Brain authors filled |
| Swansea diagnosis, seizure category, and cause | 125 / 35 / 29 | Spans in the 200 synthetic letters |
| Swansea investigations | 73 / 19 / 16 | Same letters |
| Swansea prescriptions | 112 / 28 / 26 | Drug name, dose, unit, and frequency |
| Swansea seizure frequency | 96 / 24 / 22 | Frequency fields in the letter |
| Ontology parents | 1,135 / 129 / 130 | EPIO and HPO parent ids |
| Ontology synonyms | 865 / 71 / 70 | Synonym strings. Native EPIO synonyms are 54 / 12 / 12 |

The reported score is set F1 or field F1 from `src/score_v2.py`. Training loss is next-token cross-entropy on the target JSON only. The prompt tokens are masked. Loss does not choose the prompt or the learning rate.

## Repository layout

```text
src/                  scoring, the v2 build, the frozen baseline, and QLoRA
data/epi_instruct_v2/ training and dev rows
data/epi_bench/       hashed test rows, layer A. Layer B is empty on purpose
data/licenses/        license log
results/phase3/       frozen-model scores and predictions
concept.md            one QLoRA step, with the toy arithmetic
```

`python3 src/check_ready.py` prints the gates. `python3 src/score_v2.py --check-gold --split dev` scores the gold rows against themselves. That check is 1.0 and is not a model score. `python3 src/numpy_one_step.py` recomputes the toy step in `concept.md`.

Rebuild v2 only with an explicit `--force`. That script does not rewrite v1.

```bash
python3 src/prepare_v2.py --force
```

## Running the GPU jobs

The login node has no GPU. Phase 3 and Phase 4 run on the SLURM `interactive` partition. The scripts request one L40S slice. They do not use the `general` partition.

Phase 3 scores a frozen checkpoint. Weights do not move. The prompt was chosen on Qwen3-0.6B dev and then frozen.

```bash
src/phase3_interactive.sh Qwen3-0.6B gpu:l40s.6g:1 --choose-prompt
src/phase3_interactive.sh Qwen3-8B gpu:l40s.24g:1 --split test --prompt frozen
```

Phase 4 trains a QLoRA adapter. Rank 16, alpha 32, about two epochs, effective batch 8, the seven attention and feedforward projections, 4-bit NF4 with bfloat16 compute. Dev chooses between learning rates `1e-4` and `2e-4`. The test hash is scored once, for the winning adapter only.

```bash
src/phase4_interactive.sh 1e-4 gpu:l40s.24g:1
src/phase4_interactive.sh 2e-4 gpu:l40s.24g:1
```

`src/phase4_continue.sh` waits for `results/phase4/lr_select/LR.txt`, records the winning 1.7B shuffled run as arm B, and then starts arm B at 8B and arm D at 1.7B. Arm D walks ontology, diagnosis, semiology, investigations, prescriptions, and frequency. From the second stage, replay is an equal count of earlier rows. Arm C is the no-replay control and waits until arms A, B, and D exist.

The cluster image used for these jobs has Python 3.9, PyTorch 2.8, Transformers 4.53, PEFT 0.17, bitsandbytes 0.48, and Accelerate 1.10. Training does not use the TRL library. The loop is the one in `src/phase4_qlora.py`. Set `TRANSFORMERS_OFFLINE=1` when the checkpoints are already under `models/`. Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on these virtual GPU slices.

## What this repository leaves out

| Left out | Why | How to get it |
|---|---|---|
| `models/Qwen3-0.6B`, `1.7B`, `4B`, `8B` | About 32 GB. Apache 2.0. | `huggingface-cli download Qwen/Qwen3-0.6B` and the same for `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, and `Qwen/Qwen3-8B`. Place each checkout in `models/` under that directory name. |
| Phase 4 adapters and logs | The learning-rate pair is still writing. Each adapter is also about 66 MB. | They stay on the training machine under `results/phase4/`. |
| `data/epi25/Epi25_variant_results.tsv.bgz` | 259 MB, above GitHub’s 100 MB file limit. It is not an instruction row. | Public URL in `data/epi25/FIELD_NOTE.md`. The smaller gene table is included. |
| `data/ontologies/mondo.obo` | 51 MB. GitHub warns above 50 MB. Mondo is not converted into instruction rows. | `http://purl.obolibrary.org/obo/mondo.obo` |
| `data/synthetic_letters/repo/` | Third-party checkout. It contains a README and no letters. | The 200 letters that are trained on are the Swansea set, already under `data/swansea/`. |
| EpSO | CC BY-NC-SA. It was not downloaded. | Not part of this run. |
| SZFreqExtract | The data README names no license. | Not part of v2. Swansea frequency rows are a different corpus. |
| TUH, full MELD, individual-level Epi25, HEP, Seizure Tracker, DrugBank, URMC notes, PROPHET | A data-use agreement is required. | Not in this repository. |

## Licenses and attribution

Project source in this repository has no license file yet. Each dataset keeps the license of its authors.

| Material | Terms | Record |
|---|---|---|
| Qwen3 weights | Apache 2.0 | https://huggingface.co/Qwen/Qwen3-1.7B |
| EPIO | CC BY 4.0 | https://www.ebi.ac.uk/ols4/ontologies/epio |
| Swansea / ExECTv2, 200 synthetic letters | CC BY 4.0 | https://doi.org/10.5281/zenodo.8381080 |
| Semio2Brain v1.2.3 | MIT, copyright (c) 2021 thenineteen | https://doi.org/10.5281/zenodo.4473240 |
| Human Phenotype Ontology | See the HPO license. The file header points at it. | http://purl.obolibrary.org/obo/hp.obo |
| Mondo | CC BY 4.0 | http://purl.obolibrary.org/obo/mondo.obo |
| Uberon basic | CC BY 3.0 | http://purl.obolibrary.org/obo/uberon/basic.obo |
| Six OpenFDA drug labels | CC0 | `data/drugs/FIELD_NOTE.md` |

Cite the source paper or record when you reuse a derived row. The license log is `data/licenses/LOG.md`.
