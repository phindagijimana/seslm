# Epilepsy specialist small language model — requirements

Working requirements for the specialist epilepsy small language model. Epilepsy is the first disease. MedAI, LEO, and Diraflow are out of scope; they are being built elsewhere. This project asks whether a small model can learn a defined set of epilepsy competencies.

Scope of the first experiment: terminology and ontology mapping, seizure semiology and localization, seizure classification, and seizure-frequency or phenotype extraction. Presurgical decision-making, medication-response prediction, and longitudinal reasoning are later projects. They do not have a public dataset that is complete enough to start.

Nothing here authorizes training on URMC charts. Institutional records need a separate approval before they enter training or evaluation.

## 1. What has to be true before training

| Requirement | Why it exists | Status |
|---|---|---|
| Written research questions and a frozen evaluation split | Otherwise later training overfits the only benchmark | Not written as a protocol yet. Questions are in section 2 |
| EpiKnowledge: ontology plus public terminology, with license recorded per source | Supervision and normalization have to point at a stable concept list | EPIO is local. EpSO, HPO, ILAE text are not |
| EpiInstruct v0: a few thousand provenance-labeled examples, not 100,000 | The notes' 100,000-example table is a planning target, not an available corpus | Not built |
| EpiBench: cases held out before any training, including a slice the training mixture never sees | Measures competency, forgetting, and unsupported claims | Not built |
| Base checkpoints at more than one size | The scientific claim is performance versus size, not a single fine-tune | Not downloaded for this project |
| QLoRA training stack on 1–2 GPUs | Full pretraining from scratch is out of scope | Not set up in this folder |
| License and redistribution check for every file that enters training | Public download is not permission to train, redistribute, or commercialize | Not done |
| Epileptologist review of the evaluation set | Model-generated labels cannot be the ground truth | Not arranged |

## 2. Research questions

These are the questions worth a paper. "Can we fine-tune an LLM on epilepsy text?" is already answered.

1. How small can a model be and still do each competency? Compare about 0.5B, 1–1.5B, 3B, and 7–8B under the same token budget.
2. Does a curriculum with replay beat a shuffled mixture of the same examples?
3. Do new competencies erase earlier ones, and does replaying old examples prevent that?
4. Does ontology supervision improve fine-grained labels over text-only fine-tuning?
5. Can a small student match a larger teacher on these tasks after distillation, without copying teacher errors into the test set?

Report performance per training token, backward transfer, unsupported-claim rate, and GPU-hours. A single accuracy number after training is not the result.

## 3. Literature review

Citations below were checked against the papers or dataset pages. Two claims from the chat notes are corrected at the end of this section. Papers that were named in the notes but not re-checked (SpecioSLM; an October 2026 review of clinical models under 4B parameters) are omitted rather than repeated.

### 3.1 Epilepsy language models and extraction

**EpiSemoLLM is the closest specialist model, and it covers one task.** Luo and colleagues fine-tuned Mistral-7B-Instruct on seizure semiology to predict the epileptogenic zone. The medRxiv preprint (26 May 2024; revised version 10.1101/2024.05.26.24307955) describes 865 semiology–zone pairs from 189 papers: 756 for fine-tuning and 100 for testing against a panel of epileptologists. The model beat its base model and several general LLMs. Clinicians remained stronger in some regions. The patient-level training set is not a public download. A Stevens page hosts a beta demo. This is a semiology localizer, not a multi-competency specialist, and it is a 7B fine-tune rather than a size study.

- Preprint: https://www.medrxiv.org/content/10.1101/2024.05.26.24307955v2
- Demo: https://aiepilepsy.stevens.edu/

**Semiology can be turned into supervised localization data without charts.** Semio2Brain (Alim-Marvasti et al., Brain Communications, 2022) is a literature database: 4,643 patients, 309 articles, 11,230 localization points, 2,391 laterality points, 103 regions. Each row is a published semiology with a ground truth from seizure-free surgery, concordant imaging and electrophysiology, or SEEG or stimulation. It is not 4,643 full charts, and publication bias toward temporal-lobe cases is part of the dataset design. License on the GitHub release is MIT; confirm the Zenodo license file before training.

- Paper: https://academic.oup.com/braincomms/article/4/3/fcac130/6588547
- Data: https://zenodo.org/records/4606589
- Code: https://github.com/thenineteen/Semio2Brain-Database

**Narrow fine-tuning changes epilepsy extraction by a large margin.** Xie and colleagues (BioNLP 2025) annotated King's College Hospital letters and fine-tuned generative models to emit seizures per month. Fine-tuning Ministral-8B-Instruct-2410 raised F1 about threefold versus the untuned model. The letters are institutional and are not a public training set. The annotation scheme (one number per month, plus explicit unknown and absent) is the piece to copy.

- Paper: https://aclanthology.org/2025.bionlp-1.5/

**Synthetic letters can stand in for real letters on this one task.** The same line of work released 15,099 synthetic NHS-style adult clinic letters with normalized frequency labels, rationales, and evidence spans (Journal of Biomedical Informatics, 2026; doi:10.1016/j.jbi.2026.105105; arXiv:2603.11407). Models trained only on synthetic letters reached about 0.79 micro-F1 fine-grained and 0.85–0.86 pragmatic on a clinician-checked set of 300 real letters. The authors state this does not transfer to pediatric notes or to other epilepsy tasks. The real test letters are not in the public repo.

- Data and code: https://github.com/Epilepsy-Lab/synthetic_letters_for_seizure_frequency

**Prompted 8B models can phenotype epilepsy type without epilepsy-specific weight updates, and smaller encoders lose granularity.** Xie, Litt, and colleagues (npj Digital Medicine, 11 August 2026; s41746-026-03103-5) compared a fine-tuned BERT with prompted DeepSeek-R1-Distill-Llama-8B on 309 expert-annotated notes, then ran the prompted model on 77,049 notes from 18,566 patients. On ternary epilepsy type, Matthews correlation was about 0.85 for DeepSeek, 0.73 for BERT, and 0.77 for human inter-rater agreement. BERT fell off as labels got finer; the 8B model did not. The notes are private. The open question for this project is whether a smaller model trained on the task keeps that granular performance at lower cost.

- Paper: https://www.nature.com/articles/s41746-026-03103-5

**A prompted general model is a baseline, not a specialist.** A separate Journal of Medical Internet Research paper (2025; PMC12107199) tested ChatGPT on 852 published semiology–zone pairs and 184 hospital pairs. It is evidence that semiology text is usable, and it is also evidence that an untuned frontier model is the baseline EpiBench must beat.

### 3.2 Why a small specialist can be a real result

**Small clinical models still beat in-context use of much larger general models on some note tasks.** Lehman et al. (CHIL 2023, arXiv:2302.08091) compared models from 220M to 175B on MedNLI, RadQA, and CLIP. Clinical-T5-Base (220M) slightly beat T5-Large (770M). Clinical-T5-Large roughly matched T5-XL (3B). The tasks are not epilepsy, and the general models are from that period. The design to copy is the size comparison under matched tasks, not the claim that 220M is enough for epileptology.

- Paper: https://arxiv.org/abs/2302.08091

**Continued pretraining on a domain is an established stage, and the learning rate is part of the experiment.** Gururangan et al., Don't Stop Pretraining (ACL 2020, arXiv:2004.10964), is the reference for domain-adaptive then task-adaptive pretraining. Lehman et al. also found that a bad continuation learning rate can waste domain-adaptive pretraining. If this project continues pretraining on epilepsy text, that choice has to be ablated against instruction tuning alone.

**Curated data can make a small model competent.** Gunasekar et al., Textbooks Are All You Need (2023, arXiv:2306.11644), is the reason EpiInstruct should prefer checked examples over a raw PubMed dump. It is not evidence that textbook-style epilepsy text produces clinical reasoning.

### 3.3 Training mechanisms to compare

The first experiment should compare these, on the same data budget.

| Mechanism | Source | What to implement |
|---|---|---|
| Shuffled multi-task fine-tuning | Standard supervised mixture | Control group |
| Curriculum with replay | Bengio et al., ICML 2009, curriculum learning | Order modules, keep a fraction of earlier examples |
| Retention of old competencies | Kirkpatrick et al., PNAS 2017, elastic weight consolidation | Measure forgetting even if EWC itself is only a later arm |
| Domain-adaptive pretraining | Gururangan et al., 2020 | Optional stage, not the default |
| LoRA | Hu et al., 2021, arXiv:2106.09685 | Frozen base, train low-rank updates |
| QLoRA | Dettmers et al., 2023, arXiv:2305.14314 | 4-bit base so 7–8B fits one GPU |
| One adapter per competency | Same LoRA method, separate adapters | Medication updates must not edit the semiology adapter |
| Distillation | Hinton, Vinyals, Dean, 2015, arXiv:1503.02531 | Teacher outputs on public or synthetic inputs only, then expert review of a sample |

Catastrophic forgetting is the reason sequential "fellowship" training is a hypothesis rather than the plan. Replay and separate adapters are the two protections to test.

### 3.4 What Cognita's published line actually did

Cognita Imaging's production recipe is not public. The founders' chest X-ray work is the usable precedent, and it is not an epilepsy method.

Chen, Varma, Delbrouck, Blankemeier, Chaudhari, Langlotz, and colleagues (arXiv:2401.12208, 2024) built three objects together:

- CheXinstruct, instruction–response pairs from public chest X-ray datasets. The December 2024 preprint describes about 8.5 million triplets from 32 datasets. An earlier project-page description says 28 datasets.
- CheXagent, a vision-language model. The same preprint uses a SigLIP chest X-ray encoder and a Phi-2 language model (about 2.7B), trained in stages: clinical text, image–report alignment, then joint instruction tuning. The project page describes a clinical language model, a vision encoder, and a bridge trained before instruction tuning.
- CheXbench, eight task types, plus a reader study. Residents were about 36% faster with AI-drafted reports. Attendings showed no significant editing-time difference between resident drafts and model drafts.

- Preprint: https://arxiv.org/abs/2401.12208
- Project page: https://stanford-aimi.github.io/chexagent.html

The lesson for epilepsy is the trio, not the X-ray architecture. EpiKnowledge, EpiInstruct, and EpiBench have to exist before EpiSpecialist is a result. Raw EEG or raw MRI still needs an encoder. A text SLM can only read reports, semiology, and ontology text.

### 3.5 Corrections to the chat notes

- EpiSemoLLM is a May 2024 medRxiv preprint, not a November 2026 Communications Medicine paper. The checked cohort is 865 pairs from 189 papers, not 1,272 development cases plus 83 external cases, and not 1,372 pairs from 392 studies.
- CheXagent's published model in arXiv:2401.12208 v2 is about 2.7B (Phi-2), not an 8B model. The 8B figure in the notes should not be quoted.
- EpSO (BioPortal acronym EPSO) is released under a Creative Commons Non-Commercial Share-Alike license. It can support non-commercial research. It is a poor default if the weights or the derived instruction set might later be commercialized. EPIO is CC BY 4.0.

## 4. Data requirements

Four data types, and they are not interchangeable.

| Type | Teaches | First-experiment sources | Blocker |
|---|---|---|---|
| Knowledge | Terms, parents, definitions | EPIO, EpSO if the license fits, HPO, Mondo, ILAE classification text, Uberon | License per source. ILAE documents need a terms check before bulk training |
| Instructions | The output format for a task | Generated from the ontology, then checked; Semio2Brain rows rewritten as JSON targets | Ontology questions are not clinical cases |
| Clinical text | How epilepsy is written | Synthetic seizure-frequency letters. Real King's and Penn notes are not downloadable | Synthetic data covers frequency, not the whole curriculum |
| Multimodal | MRI, EEG, outcomes | IDEAS and MELD are local imaging. TUH is signals | No paired report means no language-model example |

### 4.1 Already on disk

| Asset | Path | Use |
|---|---|---|
| EPIO OWL, 1,916 classes parsed | `Documents/med42_service/.cache/epio/epio.owl` | Terminology graph. Enrichment report sits beside it |
| IDEAS T1 and FLAIR in BIDS | `Documents/IDEAS/bids_IDEAS` | Imaging cohort only, until reports or structured findings are paired |
| IDEAS FreeSurfer derivatives | `Documents/piriform/IDEAS_data` and `Documents/IDEAS/official_freesurfer` | Morphometry, not text training |
| MELD and iEEG code and samples | `Documents/Meld_PET`, `Documents/iEEG` | Later multimodal work. Not EpiInstruct v0 |
| ICD condition tables | `Documents/clinical_data` | Code lists, not notes |

### 4.2 Still to collect for v0

Download into `Documents/LLM/data/` only after the license file is saved next to the data.

| Item | Access | Goes into |
|---|---|---|
| Semio2Brain v1.2.3 | Public Zenodo | Semiology and localization instructions |
| Synthetic seizure-frequency letters | Public GitHub, Epilepsy-Lab | Frequency extraction train set. Keep their real-letter test protocol in mind: we do not have those 300 letters |
| EpSO OWL | Public BioPortal, non-commercial license | Only if the project stays non-commercial, or use EPIO alone |
| HPO | Public | Phenotype normalization |
| ILAE seizure and epilepsy classification documents | Public pages | Classification targets. Do not scrape paywalled guidelines |
| EpiSemoLLM code, if a repository is still public | Code only | Method reference. Do not expect the 865 cases |

### 4.3 Explicitly not required to start

TUH EEG, Epi25 individual genotypes, Human Epilepsy Project, and URMC notes. Each needs an application or an IRB. They matter for later EEG encoders and genetics. They are not on the critical path of the four text competencies.

IDEAS is already local, but using it for language training still requires a text side: resection location and histopathology fields can become structured targets only where the released tables include them. Voxel data alone is not an instruction example.

### 4.4 Example schema

Every training row should carry its origin. A Semio2Brain conversion looks like this, as a target shape, not as a real row:

```json
{
  "task": "semiology_localization",
  "source": "semio2brain",
  "source_id": "",
  "input": "Rising epigastric sensation followed by oral automatisms",
  "target": {
    "semiology": ["epigastric aura", "oroalimentary automatisms"],
    "possible_localization": "temporal lobe",
    "certainty": "suggestive, not definitive"
  },
  "split": "train"
}
```

Certainty has to stay in the target. Semio2Brain associations are probabilistic.

### 4.5 Minimum counts for a first run

These are enough to measure a learning curve. They are not the 100,000-example plan.

| Task | Train | Dev | Test, frozen |
|---|---|---|---|
| Ontology mapping and parent–child | 2,000 | 200 | 200 |
| Semiology normalization and localization | 2,000 | 200 | 300 |
| Seizure or epilepsy classification | 1,000 | 150 | 200 |
| Seizure frequency from synthetic letters | 3,000 | 300 | 300, synthetic only until a local checked set exists |

Stratify by localization and by frequency bucket. Put every example from a Semio2Brain source article on one side of the split so a paper cannot leak into the test set.

## 5. Model and compute requirements

| Item | Requirement |
|---|---|
| Students | One instruct checkpoint each at roughly 0.5B, 1–1.5B, 3B, and 7–8B. Prefer a current Apache-2.0 or similarly research-usable family and keep that family fixed across sizes |
| Teacher | One stronger open medical or general model, used only to draft examples that are then checked. Not a source of unlabeled facts |
| Method | QLoRA. Rank and learning rate logged. Full-parameter fine-tuning is a later ablation if a small model plateaus |
| Objective | Next-token cross-entropy on the target JSON. Extra ontology or retention losses are a later experiment, not week one |
| Controls | A: base model, no adaptation. B: shuffled mixture. D: curriculum with replay. F: one LoRA per task. Distillation is a second wave |
| Hardware | One GPU with 24 GB is enough for 0.5B–3B QLoRA. 7–8B QLoRA wants 24–48 GB. Two GPUs cover the size sweep. No multi-week pretraining |
| Budget | On the order of 100–300 GPU-hours for the first sweep, if runs are not repeated until the split and the prompts are frozen |
| Serving | Loopback only for any chart-like text. The piriform `healthcare_coder_agent` jail is the pattern: refuse cloud URLs |

Do not train a tokenizer from scratch. Do not pretrain from random weights.

## 6. Evaluation requirements

EpiBench is a separate directory from EpiInstruct. Training code should not be able to read it except through an evaluation script.

For each competency, after every stage:

- Exact match or set F1 on normalized concepts
- Hierarchical credit for localization (lobe correct versus region wrong)
- Abstention: the model must be allowed to say evidence is insufficient
- Unsupported claims: statements not present in the input and not entailed by the ontology
- Forgetting: score on earlier competencies after a later stage
- A prompted 7–8B model with no weight update, as the Penn phenotyping paper used, so specialization has to beat prompting

Human review: an epileptologist checks the test guide and a sample of errors. Full double annotation of thousands of ontology questions is not required. It is required for any real clinic letter that enters the test set.

## 7. People, governance, and licenses

| Need | Detail |
|---|---|
| Epileptologist | Review the label guide, adjudicate the test sample, and define which localizing phrases are only suggestive |
| License log | One row per file: source URL, version, license, whether training is allowed, whether redistribution is allowed |
| EpSO | Non-commercial share-alike. Decide before download |
| EPIO | CC BY 4.0. Attribution required |
| Synthetic letters | Use the GitHub license. Adult NHS-style text only |
| URMC notes, IDEAS-linked clinical text beyond the public tables | IRB or data-use approval before any use. De-identification scripts in `clinical_data` do not by themselves authorize model training |
| PHI | No notes, MRNs, or DICOM headers in prompts to a cloud model |
| Split hygiene | Source article, patient, and letter id never cross train and test |

## 8. Repository layout to create when collection starts

```text
Documents/LLM/
  REQUIREMENTS.md
  literature/           papers and a one-paragraph note each
  data/
    licenses/
    epio/               copy or link, already parsed elsewhere
    semio2brain/
    synthetic_letters/
    epi_instruct/       generated jsonl
    epi_bench/          frozen, read-only to training
  src/                  convert, train, evaluate
```

## 9. Order of work

1. Save license files and download Semio2Brain, the synthetic letters, HPO, and the ILAE classification text.
2. Decide EpSO versus EPIO-only.
3. Convert ontology and Semio2Brain into the JSON schema. Freeze EpiBench.
4. Run the untuned 0.5B–8B models on EpiBench and record the baseline.
5. QLoRA the shuffled mixture, then the curriculum-with-replay arm, at two sizes first (about 1.5B and 7–8B). Add the other sizes only if the pipeline is stable.
6. Only then consider distillation, separate adapters, or URMC text.

## 10. What this package does not yet contain

The datasets listed in section 4.2 are not downloaded. There is no EpiInstruct file, no frozen benchmark, and no training script in this folder. EPIO and IDEAS exist elsewhere on disk and still need a license note and a converter before they count as training data.
