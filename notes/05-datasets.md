# Datasets and the research program

Availability ratings are the planning chat’s qualitative judgment of the public research ecosystem. They are not a claim that every resource is already converted into LLM training rows. The chat also said licenses were not fully audited: public access does not automatically allow training, redistribution, or commercialization. URMC clinical data needs institutional authorization.

## Four kinds of data

| Kind | What the model learns |
|---|---|
| Knowledge corpus | Facts, terminology, disease mechanisms |
| Instruction datasets | How to perform a specialist task |
| Clinical datasets | How epilepsy appears in real patients |
| Multimodal datasets | Links among narrative, imaging, EEG, and outcomes |

A ready-made instruction set is not required for every competency. Some research datasets can be rewritten as instructions if the license, labels, and quality allow it.

## Availability by competency

| Competency | Resources named | Availability in the notes |
|---|---|---|
| Neuroanatomy | Allen Brain Atlas, NeuroNames, Uberon | Strong |
| Neurophysiology | PubMed, neuroscience textbooks, OpenStax | Strong |
| Epilepsy etiology | EpSO, EPIO, HPO, Orphanet | Strong for knowledge |
| Pathophysiology | PubMed Central, epilepsy literature | Strong for knowledge |
| Seizure classification | ILAE, EpSO, TUH EEG | Strong |
| Semiology | Semio2Brain, EPISEM | Strong |
| Anatomical localization | Semio2Brain, intracranial EEG datasets | Strong |
| Epilepsy syndromes | ILAE, Orphanet, HPO | Moderate |
| EEG interpretation | TUH, CHB-MIT, Siena, SeizeIT1 | Strong |
| MRI interpretation | MELD, OpenNeuro, epilepsy imaging cohorts | Moderate–strong |
| Genetics | ClinVar, Epi25, HPO | Strong |
| Pharmacology | DrugBank, RxNorm, DailyMed | Strong for knowledge |
| Medication response | Clinical trials, patient registries | Limited |
| Differential diagnosis | Clinical cases, institutional records | Limited |
| Presurgical evaluation | Intracranial EEG and surgical cohorts | Limited |
| Surgical outcomes | Research cohorts and registries | Limited |
| Longitudinal progression | Human Epilepsy Project, EHR cohorts | Limited |
| Integrated clinical reasoning | Published cases, expert annotations | Limited |

## Semio2Brain

The notes call this the first dataset to investigate for the specialist model. Literature-derived semiology, standardized terms, and hierarchical anatomical localization. Already used in LLM epilepsy-reasoning research, according to the notes.

| Item | Figure in the notes |
|---|---|
| Patients represented | 4,643 |
| Scientific articles | 309 |
| Localization data points | 11,230 |
| Lateralization data points | 2,391 |
| Ictal semiology categories | 35 |
| Brain regions | 103 |
| Origin | University College London |

Tasks they would train: semiology extraction and normalization, localization and lateralization, neuroanatomical classification, hierarchical anatomical reasoning, and recognition of ambiguous localizing evidence.

Illustrative target, not a real extracted row:

```json
{
  "task": "semiology_localization",
  "input": "Rising epigastric sensation followed by oral automatisms",
  "target": {
    "semiology": ["epigastric aura", "oroalimentary automatisms"],
    "possible_localization": "temporal lobe",
    "certainty": "suggestive, not definitive"
  }
}
```

Limitation they emphasize: this is not 4,643 complete charts. Keep the associations probabilistic. Do not treat each point as an independent patient.

**Checked later.** Those counts match the public v1.2.3 release. Zenodo: https://zenodo.org/records/4606589. Paper: Alim-Marvasti et al., Brain Communications, 2022. GitHub license is MIT; confirm the Zenodo license file before training. Not present under `Documents/` at the time of the requirements pass.

## Ontologies and terminology

| Resource | Knowledge | Access in the notes |
|---|---|---|
| EpSO | Epilepsy and seizure terminology | Public |
| EPIO | Integrated epilepsy ontology | Public |
| HPO | Clinical phenotypes | Public |
| Mondo | Disease relationships | Public |
| Orphanet | Rare diseases and syndromes | Public |
| ILAE | Classification and guidelines | Public documents |
| Uberon | Anatomical structures | Public |
| NINDS Common Data Elements | Standardized epilepsy research variables | Public |

The notes say EPIO integrates ILAE classifications and several epilepsy ontologies, including semiology and syndromes. Tasks to generate from an ontology: definition questions, concept classification, relationship prediction, synonym normalization, hierarchy reasoning, and consistency checking. That can start without confidential patient data. It teaches formal knowledge and does not replace clinical cases.

**Checked later.** EPIO is already local: `Documents/med42_service/.cache/epio/epio.owl`, 1,916 classes parsed, CC BY 4.0. EpSO on BioPortal (acronym EPSO) is Creative Commons Non-Commercial Share-Alike. Decide before download if a later commercial use is possible.

## EEG and seizure detection

The notes summarize annotated scalp EEG hours, attributed to the SzCORE benchmark: SeizeIT1 about 4,200 hours, TUH about 1,500, CHB-MIT 982, Siena 128.

| Dataset | Subjects | Seizures | Access |
|---|---|---|---|
| TUH Seizure Corpus | 675 | 4,029 | Registration |
| CHB-MIT | 23 | 198 | Open |
| Siena | 14 | 47 | Open |
| SeizeIT1 | 42 | 182 | Public research dataset |

Also named: TUH EEG Events, TUH EEG Epilepsy Corpus, neonatal seizure datasets, and intracranial repositories.

Tasks: seizure detection, seizure classification, epileptiform discharges, onset and offset, EEG report interpretation, seizure localization.

Architectural split in the notes: raw EEG needs a signal encoder. A text-only SLM can read EEG reports. Integrated intelligence needs both.

## Intracranial EEG

| Dataset | Contents | Access |
|---|---|---|
| Epilepsy iEEG Multicenter Dataset | ECoG, sEEG, seizure-onset annotations, intervention contacts, four centers | Open |
| Multi-Expert Seizure Annotation | 78 seizures, 29 patients, independent epileptologist annotations | Open |
| NeuroVista | Intracranial seizure recordings | Public |
| OpenNeuro epilepsy iEEG studies | Additional studies | Per dataset |

The multi-expert set is valued because it contains agreement, not only a single label. Uses: onset localization, propagation, disagreement, uncertainty, and the relation between onset and intervention targets.

## MRI, lesions, and surgery

| Dataset | Contents in the notes | Access |
|---|---|---|
| IDEAS | 442 drug-refractory focal epilepsy patients who had resection, plus 100 healthy controls. Preoperative T1, FLAIR where available, surfaces, volumetric parcellations, demographics | OpenNeuro |
| MELD focal cortical dysplasia | 1,185 participants, 23 centers. Structural MRI and cortical surface features. Full individual-level data is not an unrestricted download | Project-controlled |
| Bonn Open Presurgery MRI | Epilepsy with FCD type II | Public research dataset |
| EPISURG | Postoperative MRI for quantitative analysis of resective surgery | Public research dataset |

Language-model training still needs paired reports, structured findings, or expert interpretations. Raw MRI is not enough.

**Checked later.** IDEAS imaging is already local under `Documents/IDEAS/bids_IDEAS` and FreeSurfer derivatives under `Documents/piriform/IDEAS_data` and `Documents/IDEAS/official_freesurfer`. OpenNeuro `ds005602` is the raw T1 and FLAIR release. Processed masks and demographics are described by the dataset authors as living on figshare and cnnp-lab, not only in the OpenNeuro raw tree. MELD code and data directories also exist locally. Neither is an instruction corpus until text or structured findings are paired.

## Genetics

| Dataset | Contents | Access |
|---|---|---|
| Epi25 | Genetic associations across epilepsy subtypes | Public summary data |
| Epi25 AnVIL | Individual-level genetic and phenotype data | Controlled |
| ClinVar | Variants and clinical significance | Public |
| Epilepsy Genetics Initiative | Epilepsy-associated variants | Mixed |
| GeneReviews | Expert-reviewed genetic disease descriptions | Public reading |
| epiGAD | Epilepsy genetic association studies | Public |

The notes say the 2024 Epi25 study analyzed exomes from 20,979 people with epilepsy. Gene-level and variant-level summaries are public. Individual sequences need authorization.

Tasks: gene–disease association, genotype–phenotype relations, syndrome classification, inheritance, and interpretation of documented variant significance. They want a knowledge graph beside the SLM so current variant classifications are retrieved rather than memorized.

## Pharmacology

| Resource | Material |
|---|---|
| DailyMed | Indications, contraindications, prescribing information |
| RxNorm | Medication terminology |
| DrugBank | Mechanisms and interactions. Licensing restrictions apply |
| ClinicalTrials.gov | Epilepsy trials and reported results |
| OpenFDA | Adverse events and drug labeling |
| ILAE | Treatment recommendations and clinical criteria |
| American Epilepsy Society | Practice guidelines |

Enough, in the notes, for a pharmacology knowledge curriculum. Not enough to learn which drug will work for a particular patient. That needs individual treatment and outcome data and a treatment of confounding.

## Clinical notes and phenotyping

### Synthetic seizure-frequency letters

Journal of Biomedical Informatics, 2026, as cited. 15,000 synthetic training letters in the experiments they describe. Models trained on synthetic epilepsy clinic letters and tested on real clinician-reviewed letters. A medically oriented 4B model: micro-F1 about 79% fine-grained and 86% pragmatic.

The notes say this shows task-specific synthetic epilepsy data can transfer to real extraction, and does not yet show transfer to other epilepsy tasks or to pediatric populations.

**Checked later.** doi:10.1016/j.jbi.2026.105105 and arXiv:2603.11407. About 15,099 synthetic NHS-style adult letters with labels, rationales, and evidence spans. Code and data: https://github.com/Epilepsy-Lab/synthetic_letters_for_seizure_frequency. Real test letters are not in that public repo. The paper limits the claim to adult epilepsy clinic letters.

### University of Pennsylvania epilepsy NLP

| Resource | Scale in the notes | Availability |
|---|---|---|
| Seizure-frequency extraction corpus | About 79,000 notes | Private |
| Manually annotated notes | 1,000 | Private |
| Epilepsy and seizure-type phenotyping | Tens of thousands of notes | Private |
| Seizure-freedom classifier | Model weights | Public |
| Seizure-frequency extractor | Model weights | Public |

Notes say the original clinical text cannot be shared. Code and trained models were released. Named starting points: a Penn epilepsy NLP repository, a BioClinicalBERT seizure-freedom model, and a RoBERTa seizure-frequency model. Those can be baselines or MedAI components. Their predictions can be weak supervision only if independently validated.

## Longitudinal data

| Resource | Contents | Access |
|---|---|---|
| Human Epilepsy Project | Prospective observational cohorts: progression, treatment response, outcomes. Notes cite 448 HEP1 participants and 34 centers. Possible seizure diaries, medication histories, MRI, longitudinal clinical variables | Application |
| Seizure Tracker | Patient-reported seizure histories. De-identified exports may be requested | Research request, institutional oversight |

The notes warn that patient-reported diaries and clinician-verified records are not interchangeable.

## EpiSemoLLM’s training set, as the notes stated it

1,372 surgically verified semiology–zone pairs from published literature and a retrospective cohort. 392 published studies. Repository includes fine-tuning, literature retrieval, knowledge-graph construction, and conversion tools. Patient-level training data are not in the public repository. The notes call this a methodological starting point, not a complete downloadable training set.

**Checked later.** The medRxiv preprint describes 865 pairs from 189 papers, with 756 used to fine-tune Mistral-7B and 100 held out. See [02-literature.md](02-literature.md). Use the preprint counts, not the 1,372 / 392 figures, until a later paper actually reports those numbers.

## Where the notes say the gaps are

Strong: medical terminology, neuroanatomy, EEG signal analysis, genetic associations.

Good: semiology and localization, pharmacological knowledge, structural neuroimaging.

Moderate: epilepsy syndromes, clinical phenotype extraction.

Limited: medication response, differential diagnosis, longitudinal disease modeling.

Scarce: presurgical reasoning, multimodal clinical reasoning.

The scarce areas are also where they see the most original research. They did not find one open dataset that, for the same patients, contains all of: clinical history and semiology, medications and response, MRI, PET, and EEG findings, multidisciplinary presurgical discussion, surgery and pathology, long-term outcomes, and expert explanations of decisions. Pieces exist separately. Joining them is a different project, and it is where they place an institutional epilepsy environment plus MedAI and LEO.

## EpiInstruct, as proposed

Inspired by CheXinstruct. The contribution is not a document pile. It is heterogeneous sources turned into standardized, provenance-preserving tasks.

Pipeline: ontologies, literature, guidelines, notes, imaging findings, EEG findings, genetics, medications, and outcomes go through cleaning, normalization, deduplication, and provenance; then instruction generation for extraction, classification, relationships, reasoning, and uncertainty; then verification by source grounding, ontology checks, and expert review.

Planning targets, not counts of labeled examples already in hand:

| Module | Target examples |
|---|---|
| Neuroanatomy and physiology | 10,000 |
| Etiology and pathophysiology | 10,000 |
| Seizure classification | 5,000 |
| Semiology and localization | 10,000 |
| Epilepsy syndromes | 5,000 |
| EEG report interpretation | 10,000 |
| MRI report interpretation | 10,000 |
| Genetics | 5,000 |
| Pharmacology | 10,000 |
| Clinical phenotype extraction | 15,000 |
| Longitudinal reasoning | 5,000 |
| Presurgical evidence synthesis | 3,000 |
| Integrated reasoning and uncertainty | 2,000 |
| Total | 100,000 |

Origins they want labeled explicitly: structured datasets, literature, synthetic generation, and manual annotation.

They would not wait for 100,000 examples. Start with a few thousand high-quality ones and measure the learning curve.

### Scale calculator in the notes

For 100,000 examples, 500 tokens each, 3 epochs: 50 million dataset tokens and 150 million tokens processed. For a 3B model they illustrate FP16 weights at 6 GB and 4-bit weights at 1.5 GB, excluding activations, optimizer state, adapters, and runtime overhead. They call this a realistic size for parameter-efficient fine-tuning on academic GPUs, and not enough to pretrain a general language model from scratch.

## Download checklist from the notes

Listed as 0 of 12 done at the time of the chat.

| # | Item | Role |
|---|---|---|
| 1 | Semio2Brain | Semiology and localization |
| 2 | EPIO | Epilepsy knowledge structure |
| 3 | EpSO | Epilepsy terminology |
| 4 | HPO | Clinical phenotypes |
| 5 | Synthetic epilepsy letters | Clinical extraction training |
| 6 | EpiSemoLLM | Existing specialist training framework |
| 7 | Penn epilepsy NLP | Extraction baselines |
| 8 | IDEAS | Epilepsy neuroimaging |
| 9 | TUH EEG | EEG signals and annotations |
| 10 | Epi25 | Genetic knowledge |
| 11 | ILAE | Classification and guidelines |
| 12 | Human Epilepsy Project | Longitudinal access request |

**Local status when the requirements file was written.** EPIO is on disk. IDEAS imaging is on disk. Semio2Brain, the synthetic letters, EpSO, HPO, TUH, Epi25, and HEP were not found as local copies. EpiSemoLLM patient data are not public. Penn notes are not public.

## Four projects and their durations

| Project | Contribution | Duration in the notes |
|---|---|---|
| EpiKnowledge | Integrated epilepsy knowledge corpus and ontology | 1–2 months |
| EpiInstruct | Standardized specialist instruction dataset | 2–4 months |
| EpiBench | Independent specialist competency benchmark | 2–4 months |
| EpiSpecialist | Small-model training, distillation, and curriculum experiments | 3–6 months |

Timelines can overlap. They assume dedicated engineering and clinical collaborators.

The first training experiment should use four competencies, because data and evaluation targets are comparatively accessible:

1. Epilepsy terminology and ontology mapping
2. Seizure semiology and localization
3. Seizure classification
4. Clinical phenotype and seizure-frequency extraction

Longitudinal reasoning and multimodal integration come after the training method is established.

## Closing assessment in the notes

There is enough public material to begin an epilepsy-specialized small language model without waiting for institutional charts.

There is not enough verified public data to claim a comprehensive AI epileptologist that can do reliable integrated clinical decision-making.

The largest opportunity they name is the missing dataset infrastructure. Even if a future general model beats the specialized SLM, a disease-specific instruction set and benchmark can keep scientific value. Given an existing epilepsy research environment, they single out EpiInstruct and EpiBench.

Infrastructure map at the end of the chat:

| Piece | Purpose |
|---|---|
| EpiKnowledge | What the specialist needs to know |
| EpiInstruct | How the specialist learns |
| EpiBench | How competence is measured |
| EpiSpecialist | The trained model |
| MedAI | Patient-specific evidence extraction |
| LEO | Longitudinal patient intelligence |
| Veritas | Independent validation |

Limitations the chat recorded: principal datasets and several studies were checked, but not every dataset was downloaded or every license audited. Training volumes and timelines are planning estimates. Any use of institutional clinical data requires authorization.
