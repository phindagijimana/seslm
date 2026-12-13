# Literature in the notes

Each entry records what the planning chat claimed. Lines marked **Checked later** come from a follow-up verification, not from the original notes. Unmarked quantitative claims were not re-audited when these notes were filed.

## Epilepsy-specific models and extraction

### EpiSemoLLM

The notes call this the closest published work to one part of SESLM: an epilepsy-adapted 7B model that predicts epileptogenic regions from seizure semiology. They attribute it to Communications Medicine, November 2026, and describe parameter-efficient fine-tuning, structured epilepsy knowledge, and literature retrieval.

Figures as stated in the notes:

| Cohort | N |
|---|---|
| Development cases | 1,272 |
| Held-out cases | 100 |
| External cases | 83 |

The notes say the model had the strongest overall localization among the language models evaluated and beat the median participating epileptologist on the held-out cohort, while clinicians remained stronger in some regions, including frontal and insular localization.

A later section of the same notes gives a different construction: 1,372 surgically verified semiology–epileptogenic-zone pairs from 392 published studies plus a retrospective clinical cohort. It says the public repository has fine-tuning, retrieval, knowledge-graph, and conversion tools, and that patient-level training data are not included.

Improvements the notes propose on top of this paper:

- Test 0.5B, 1B, and 3B models against the 7B result.
- Compare curriculum training with ordinary fine-tuning.
- Extend past semiology to etiology, syndromes, and longitudinal disease.
- Measure retention when new competencies are added.
- Integrate patient-specific imaging and EEG, not semiology text alone.

The notes say not to claim SESLM is the first epilepsy-specialized language model. Differentiation is training method, model size, and breadth of competencies.

**Checked later.** The public preprint is medRxiv, 26 May 2024, revised as 10.1101/2024.05.26.24307955. It fine-tunes Mistral-7B-Instruct on 865 semiology–zone pairs from 189 papers: 756 for training and 100 for a test against epileptologists. It is not a November 2026 Communications Medicine paper, and the 1,272 / 83 and 1,372 / 392 figures do not match that preprint. A beta demo is at https://aiepilepsy.stevens.edu/. The patient-level set is not a public download. https://www.medrxiv.org/content/10.1101/2024.05.26.24307955v2

### Automated epilepsy and seizure-type phenotyping

University of Pennsylvania. npj Digital Medicine, August 2026, as cited in the notes. A fine-tuned BERT was compared with DeepSeek-R1-Distill-Llama-8B. The 8B model was prompted, not further trained on epilepsy weights. The notes say it was then run on 77,049 notes from 18,566 patients.

Matthews correlation as stated in the notes. Human values are inter-rater agreement, not an accuracy ceiling. Six-class numbers were attributed to a preprint.

| Task | DeepSeek 8B | BERT | Human agreement |
|---|---|---|---|
| 3-class epilepsy | 0.9 | 0.7 | 0.8 |
| Binary seizure | 0.7 | 0.6 | 0.5 |
| 6-class epilepsy | 0.7 | 0.6 | 0.7 |

The notes say BERT deteriorated as labels became finer. Opportunity they draw: can a much smaller generative model, trained on granular epilepsy phenotypes, keep the 8B model’s reasoning advantage at lower cost? This work is also marked as relevant to MedAI and LEO.

**Checked later.** The published paper is real: npj Digital Medicine, 11 August 2026, https://www.nature.com/articles/s41746-026-03103-5. On 309 expert-annotated notes, ternary epilepsy-type MCC was about 0.85 for prompted DeepSeek, 0.73 for fine-tuned BERT, and 0.77 for human inter-rater agreement. Deployment on 77,049 notes from 18,566 patients matches the paper. The notes’ chart rounded those figures.

### Seizure-frequency extraction

King’s College London. BioNLP 2025. The notes say fine-tuning Ministral-8B improved F1 about threefold versus the untuned model, extracting seizure frequency from outpatient letters and normalizing it to seizures per month.

https://aclanthology.org/2025.bionlp-1.5/

The notes suggest extending this inside LEO to frequency trajectories, medication exposure, treatment response, diagnostic changes, and intervention outcomes.

**Checked later.** The paper matches that claim. The annotated letters are institutional, not a public training set. A follow-on Journal of Biomedical Informatics paper (2026, doi:10.1016/j.jbi.2026.105105) released about 15,099 synthetic adult letters: https://github.com/Epilepsy-Lab/synthetic_letters_for_seizure_frequency. The notes’ dataset section describes that study in more detail; see [05-datasets.md](05-datasets.md).

### Do We Still Need Clinical Language Models?

CHIL 2023. Twelve models from 220 million to 175 billion parameters. The notes say relatively small clinical models, including a 345-million-parameter model, could outperform the in-context learning approaches they evaluated on specific clinical tasks.

This is the paper the notes recommend as foundational for the “small specialist” hypothesis. Limitation they record: selected tasks and older general-purpose models. It does not show that a small model replaces a modern large model on every specialist reasoning task.

**Checked later.** Lehman et al., arXiv:2302.08091. Clinical-T5-Base is 220M and slightly beat T5-Large (770M) on MedNLI, RadQA, and CLIP. Clinical-T5-Large roughly matched T5-XL (3B). The notes’ “345 million” figure was not the T5-Base size in that paper.

### Me-LLaMA

npj Digital Medicine, 2025, as cited. Continued pretraining plus instruction tuning of Llama models on biomedical literature and clinical notes. The notes state 129 billion pretraining tokens, 214 thousand instruction examples, and models at 13B and 70B. The contrast they draw: SESLM asks whether disease-specific data can specialize models at much smaller scales.

**Checked later.** Not re-audited when the requirements file was written.

### SpecioSLM

Applied Sciences, 2026, as cited. A 3.8B model trained from Malaysian clinical practice guidelines, with synthetic instructions, QLoRA, 4-bit quantization, and RAG for offline access. The notes call it an engineering precedent, and they say guideline question-answering is not validated specialist clinical reasoning.

**Checked later.** Not re-audited.

### Epilepsy ontology plus an LLM for Dravet syndrome

2026 paper titled in the notes “Human in the Loop: Embedding Medical Expert Input in Large Language Models for Clinical Applications.” Gemini plus few-shot prompting and an epilepsy ontology to extract Dravet-related information. The notes state 2,152 terms and 2,851 logical axioms. They treat this as specialization inside one syndrome, and as a reason to move ontology grounding from inference time into training.

**Checked later.** Not re-audited.

### Systematic review of clinical small language models

October 2026, as cited. The notes say the review found 11 eligible studies of clinical language models with 4 billion parameters or fewer, that local deployment is feasible, and that the evidence is not enough to claim general superiority or equivalence to larger models. Calibration, uncertainty, and real-world deployment were described as underexplored. The notes call that a research gap.

**Checked later.** Not re-audited. Do not cite the “11 studies” figure as established without reading the review.

### ChatGPT semiology study

Mentioned in the dataset portion only indirectly through EpiSemoLLM’s literature. A separate JMIR / PMC paper evaluated ChatGPT on published and hospital semiology–zone pairs.

**Checked later.** PMC12107199. Public cohort about 852 pairs from 193 papers; private cohort 184 pairs. Useful as a prompted-general-model baseline, not as a specialist training set.

## Cognita and CheXagent

Cognita Imaging is the notes’ precedent for specialty foundation models rather than a general medical chatbot. Founders named: Louis Blankemeier, Zhihong Chen, and Akshay Chaudhari, Stanford. Strategy in three stages:

1. Models that perform existing radiology tasks.
2. Additional diagnostic and predictive value from imaging.
3. Extension to pathology, omics, laboratory results, and EHRs.

The notes say Radiology Partners acquired Cognita in 2025, with access to a network of about 4,000 radiologists.

### CheXagent as described in the notes

Narrow domain: chest X-ray interpretation, across many tasks, not all of medicine or all of radiology.

| Piece | Notes’ description |
|---|---|
| CheXinstruct | 6 million instruction–image–answer examples |
| CheXagent | 8B vision-language model |
| CheXbench | 8 clinical tasks |

Training stages in the notes:

| Stage | What happens |
|---|---|
| 0 | Clinical language model. Start from Mistral-7B. Adapt on biomedical literature, clinical text, and general knowledge |
| 1 | Specialized vision encoder from paired images and clinical text |
| 2 | Vision-language bridge between image features and the language model |
| 3 | Multi-task instruction fine-tuning with balanced mixtures |

Data sources named: PubMed Central, MIMIC-IV, MIMIC-CXR, PadChest, BIMCV-COVID-19. Instruction data assembled from 28 public datasets.

The notes also say a later reader study found a 36% time saving for residents using AI-drafted reports, and no statistically significant editing-time difference for attendings between resident drafts and AI drafts.

They warn that this published methodology should not be assumed to be Cognita’s current commercial recipe. Parameter counts, full datasets, schedules, and distillation for the product were not verified in the chat.

### Cognita evaluation contract

September 2026, as stated. A $1.29 million FDA research contract to study scalable evaluation of AI-generated radiology reports, planned at 1 million exams. Multiple language models act as a jury. Radiologists review clinically significant disagreements. Targets: hallucinations, omissions, rare failures, and differences across sites. The notes treat this as a lesson for Veritas: evaluation infrastructure can itself be a product. The contract is research on evaluation, not FDA marketing authorization of a diagnostic model.

**Checked later.** CheXagent’s December 2024 preprint (arXiv:2401.12208) describes about 8.5 million instruction triplets from 32 datasets, a SigLIP chest X-ray encoder, and a Phi-2 language model of about 2.7B, trained in stages: clinical text, image–report alignment, then joint instruction tuning. The project page describes a clinical language model, a vision encoder, a bridge, and 28 datasets, which is the version the notes followed, including the 36% resident time saving. The notes’ “8B” and “6 million examples” figures should not be quoted as the preprint’s model. Cognita’s proprietary recipe and the FDA contract figures were not re-verified here. https://arxiv.org/abs/2401.12208

### Translation table from the notes

| Cognita / CheXagent | Epilepsy equivalent |
|---|---|
| CheXinstruct | EpiInstruct |
| CheXagent | EpiSpecialist |
| CheXbench | EpiBench |
| Chest X-ray images | Brain MRI, EEG, and sEEG |
| Radiology reports | Epilepsy clinical narratives |
| Radiological findings | Epilepsy phenotypes |
| Radiologist evaluation | Epileptologist evaluation |
| Report drafting | Presurgical evidence synthesis |
| Clinical workflow validation | MedAI and LEO deployment |
| Radiology-specific language model | Epilepsy-specific language model |
| Chest X-ray vision encoder | MRI and PET encoders |
| Imaging–report alignment | MRI, EEG, and clinical-report alignment |
| Radiology instruction tuning | Epilepsy competency-based tuning |
| Radiology report evaluation | Epilepsy evidence and reasoning evaluation |
| Radiologist feedback | Epileptologist feedback |
| Radiology workflow integration | MedAI, LEO, and Diraflow |

The lesson they want kept: build the dataset, the model, the benchmark, and the clinical application together. Epilepsy also has to integrate evidence across modalities and across time, which a single chest X-ray exam does not.

## Method papers the notes assign as the curriculum

| Paper | Year | Concept |
|---|---|---|
| Curriculum Learning — Bengio et al. | 2009 | Progressive training order |
| Distilling the Knowledge in a Neural Network — Hinton, Vinyals, Dean | 2015 | Knowledge distillation |
| Overcoming Catastrophic Forgetting in Neural Networks — Kirkpatrick et al. | 2017 | Retaining earlier capabilities |
| Don't Stop Pretraining — Gururangan et al. | 2020 | Domain-adaptive and task-adaptive pretraining |
| LoRA — Hu et al. | 2021 | Parameter-efficient adaptation |
| QLoRA — Dettmers et al. | 2023 | Low-memory fine-tuning |
| Textbooks Are All You Need | 2023 | Small models and curated data |
| Do We Still Need Clinical Language Models? | 2023 | Small specialized clinical models |
| CheXagent | 2024 | Staged specialty multimodal training |
| EpiSemoLLM | 2026 in the notes; 2024 preprint on medRxiv | Epilepsy-specific adaptation |

The notes also name a prompted ChatGPT semiology paper and the Penn and King’s epilepsy NLP papers above as the applied neighbors of SESLM.

## Novelty the notes refuse

“Can we fine-tune an LLM on epilepsy data?” is already demonstrated. The six questions they want instead:

| Question | Contribution |
|---|---|
| How small can an effective medical specialist be? | Parameter-efficient specialization |
| Does a structured curriculum beat randomly mixed training? | Medical curriculum learning |
| Can new competencies be added without forgetting old ones? | Continual specialist learning |
| Can ontologies improve granular medical understanding? | Knowledge-grounded learning |
| Can specialist modules collaborate better than one large model? | Modular medical intelligence |
| Can models integrate longitudinal evidence reliably? | Temporal clinical reasoning |

A fine-tune-on-epilepsy-documents paper is described as unlikely to be enough for a major general AI conference. A training method that also transfers to cardiology, oncology, and other domains is the stronger claim they want.
