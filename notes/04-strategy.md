# MedAI, LEO, and the rest of the program

Strategic ratings in this file are the planning chat’s judgments about the proposed products. They are not a market study.

## Four systems

| System | Kind of intelligence | Question it answers |
|---|---|---|
| SESLM | Disease knowledge and specialist competencies | What does the machine know, and how well can it apply that knowledge? |
| MedAI | Clinical data intelligence | What do we know about this patient? |
| LEO | Longitudinal patient intelligence | How has this patient’s disease evolved? |
| Diraflow | Clinical workflow intelligence | What has been done, and what remains unresolved? |

Conventional extraction in the notes: one note goes into an LLM and a summary comes out. LEO is supposed to keep a temporally organized record: onset and progression, changes in diagnosis and phenotype, medication start, stop, and response, changes in imaging and EEG, interventions and outcomes, and links between events. The hard part they name is temporal order, contradictions, historical versus current status, and provenance of every observation. Statistics, temporal models, and data engineering sit beside the language model.

Uses they list for a persistent patient representation: disease progression, treatment effectiveness, time-to-event analysis, longitudinal biomarkers, clinical pathways, patient stratification, outcome prediction, and real-world evidence.

Veritas is the independent evaluation layer across models, datasets, and workflows. The Cognita FDA evaluation contract is cited as the analogy: evaluation can be its own scientific and commercial object. See [02-literature.md](02-literature.md).

## Comparative ratings

First table in the notes, qualitative:

| Dimension | Specialist SLM | MedAI | LEO |
|---|---|---|---|
| Foundational AI research | Very high | High | High |
| Immediate clinical utility | Moderate | Very high | Very high |
| Cross-disease applicability | Limited initially | Very high | Very high |
| Commercial opportunity | Moderate | High | Very high |
| Technical differentiation | High if validated | Moderate–high | High |
| Dependency on proprietary data | Moderate | High | Very high |
| Risk of model commoditization | High | Moderate | Lower |
| Near-term feasibility | Moderate | High | Moderate–high |

Second table, five-point scale:

| Dimension | Specialist | MedAI | LEO |
|---|---|---|---|
| Fundamental AI research | 5 | 3 | 4 |
| Immediate research utility | 3 | 5 | 5 |
| Commercial applicability | 3 | 5 | 5 |
| Cross-disease scalability | 3 | 5 | 5 |
| Near-term feasibility | 3 | 5 | 4 |
| Potential defensibility | 3 | 4 | 5 |

Reasons they give:

- MedAI has the nearer value because hospitals already have unstructured records and need reliable structured evidence. A better open model next year can be swapped in. A product whose only asset is one fine-tuned checkpoint is exposed to the next general model.
- LEO has the longer-term value because disease evolves and most records are still encounter-sized.
- SESLM has the sharper machine-learning question and the higher commoditization risk.

Near-term clinical utility, commercial return: prioritize MedAI and LEO. Foundational research: the specialist model can be the more interesting scientific question.

## How they would combine the projects

Not three competing projects. One stack:

1. Medical knowledge: literature, ontologies, guidelines, clinical concepts.
2. A library of replaceable disease models and adapters: epilepsy, TBI, dementia, others.
3. MedAI extracts, normalizes, and verifies clinical information.
4. LEO builds longitudinal patient evidence.
5. Diraflow, cohort discovery, outcome research, trial matching, precision-medicine research, and registries sit on that evidence.
6. Veritas evaluates independently.

MedAI and LEO stay model-agnostic. SESLM is one component whose scores can be compared with alternatives. If the specialized model does not win, the evidence infrastructure still stands.

A data cycle they describe, with a warning: MedAI proposes annotations, LEO orders them in time, experts verify, and the authorized result can train the specialist. Model-generated labels must not become ground truth by default. Training and evaluation cohorts stay separate. Otherwise the system rehearses its own mistakes.

## Effort splits proposed in the notes

First suggestion, assuming limited engineering and annotation capacity:

| Share | Work |
|---|---|
| 40% | MedAI, clinical evidence extraction |
| 35% | LEO, longitudinal intelligence |
| 20% | Specialist SLM training research |
| 5% | Exploratory multimodal research |

Later suggestion:

| Share | Work |
|---|---|
| 70% | Applied research, MedAI and LEO |
| 30% | Fundamental research, specialist SLMs: size, curriculum, ontology, distillation, continual learning |

The applied track is supposed to create expert-reviewed datasets the fundamental track can use, subject to institutional permission.

## Papers they would try to write

First list:

| Paper | Question |
|---|---|
| EpiBench | How do we measure epilepsy-specific language-model competencies? |
| EpiSpecialist | Can curriculum-guided training produce parameter-efficient disease specialists? |
| EpiDistill | Can small models acquire granular clinical skills from larger teachers? |
| MedAI | Can ontology-grounded extraction produce reliable structured clinical evidence? |
| LEO | Can longitudinal evidence modeling support new disease-trajectory analyses? |

Second list:

| Manuscript | Contribution |
|---|---|
| How Small Can a Medical Specialist Be? | Size versus disease-specific competency |
| Ontology-Guided Curriculum Learning for Medical Language Models | Structured versus conventional training |
| Continual Specialization of Small Clinical Language Models | Acquisition and retention |
| MedAI: Evidence-Grounded Clinical Phenotyping | Clinical information extraction |
| LEO: Longitudinal Disease Intelligence from Clinical Narratives | Temporal patient representations |
| Multimodal Evidence Integration in Precision Epilepsy | Clinical, MRI, and EEG evidence together |

Venues named:

| Venue | Fit they assign |
|---|---|
| ICLR, NeurIPS, ICML | A training method that generalizes |
| ACL, EMNLP, BioNLP | Specialist language models and clinical extraction |
| MLHC, CHIL | Clinical AI methods and evaluation |
| npj Digital Medicine | Clinical validation and healthcare systems |
| Journal of Biomedical Informatics | Ontologies and clinical knowledge representation |
| Epilepsia | Epilepsy phenotyping and clinical research |
| Brain Communications | Multimodal neurological disease analysis |

## Larger vision

Epilepsy is a testbed for a method of making small medical specialists. If the method works, the notes would try it on TBI, dementia, cardiology, oncology, and endocrinology. The invention they care about is the reproducible method: ontology, curriculum, distillation, continual learning, and evaluation. The epilepsy checkpoint is the first instance.

## Recommendations stated at the end of the chat

- Build MedAI and LEO as the primary applied infrastructure.
- Use epilepsy as the first disease-specific environment.
- Start from existing small pretrained models, not from scratch.
- Test curriculum learning, ontology grounding, and distillation in controlled experiments.
- Find out whether smaller models reach specialist-level performance on defined competencies.
- Keep evaluation independent of the models being evaluated.
- Prefer owning the patient-evidence and longitudinal layer over owning one set of weights.
- Do not pretrain a new model from scratch unless experiments give a reason.
- Unresolved: size and quality of authorized clinical data, epileptologists for annotation, institutional IP, whether the curriculum actually helps, and Cognita’s unpublished production recipe.

Overall line of the notes: more long-term value in the evidence layer than in a particular checkpoint, and a scientific method for efficient medical specialists can still be a research contribution and the intelligence inside MedAI and LEO.
