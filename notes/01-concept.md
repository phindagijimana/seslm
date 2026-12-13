# What SESLM is

Source: planning chat on a disease-specific epilepsy model. Hypothetical numbers in the chat were teaching illustrations, not measured results.

## The proposal

SESLM is a disease-specific small language model that develops deep expertise inside epilepsy, analogous to how a physician specializes in epileptology. It is more specific than “a medical LLM.”

The research question:

> Can we trade breadth of knowledge for depth of expertise, allowing a relatively small model to match or outperform much larger models within a narrowly defined medical domain?

Restricting training text to epilepsy does not by itself make a better epilepsy specialist. Organization of knowledge, training order, learning objectives, and evaluation decide whether it works.

This project studies how a machine acquires specialized medical expertise. MedAI and LEO study how AI extracts, organizes, and interprets patient-specific evidence. The notes treat them as complementary, not as the same project. The specialist model can sit inside MedAI and LEO as a replaceable component.

## Analogy to training an epileptologist

Neural network training is not biologically equivalent to human learning or clinical experience. The table is a methodology, not a claim of biological equivalence.

| Human specialist | Specialized language model |
|---|---|
| General education | General language pretraining |
| Medical school | Biomedical domain adaptation |
| Neurology residency | Neurological domain adaptation |
| Epilepsy fellowship | Epilepsy-specific training |
| Clinical case experience | Case-based fine-tuning |
| Board examinations | Specialist evaluation benchmark |
| Continuing education | Retrieval and continual learning |

Disciplines the notes place under this idea:

| Discipline | Role |
|---|---|
| Curriculum learning | Order examples in a meaningful sequence |
| Domain-adaptive pretraining | Develop expertise in a domain |
| Continual learning | Add capabilities without losing previous ones |
| Multi-task learning | Learn related tasks together |
| Knowledge distillation | Transfer expertise into a smaller model |
| Modular learning | Independently trainable specialist components |
| Neuro-symbolic AI | Learned representations plus formal knowledge |
| Parameter-efficient learning | Specialize without updating every parameter |

## Training one aspect at a time

Pretraining and fine-tuning can both be staged. A model is a function with parameters θ. After dataset A, save the model and continue on dataset B:

θ₀ → θ_A → θ_B

Nothing requires every example to be shown at once. The same parameters can support many capabilities, so updating them for capability B can damage capability A. That is catastrophic forgetting.

### Mechanism A — Sequential specialization

Closest to a medical curriculum. The notes list this order:

1. Pretrained 3B language model
2. Neuroanatomy and neuroscience
3. Epilepsy etiology and pathophysiology
4. Seizure classification and syndromes
5. Semiology and localization
6. EEG and imaging interpretation
7. Pharmacology and treatment
8. Integrated clinical cases

Benefit: progressive acquisition, failures are easier to diagnose, each stage can be evaluated alone. Risk: after extensive pharmacology training, localization can deteriorate.

### Mechanism B — Multi-task learning

Train etiology, semiology, EEG, MRI, treatment, and syndromes in mixed batches on one shared model. Conceptual objective:

L = Σ λᵢ Lᵢ

Each Lᵢ is a task loss and λᵢ sets its weight. Related tasks can share knowledge. Poorly balanced tasks can interfere.

### Mechanism C — Progressive curriculum with replay

The notes call this the preferred mechanism to test for one integrated specialist. New topics are introduced while earlier topics continue.

Illustrative mixtures, not optimized proportions:

| Stage | Foundations | Etiology | Semiology | Diagnostics | Integrated cases |
|---|---|---|---|---|---|
| 1 | 100% | | | | |
| 2 | 25% | 75% | | | |
| 3 | 15% | 20% | 65% | | |
| 4 | 10% | 15% | 20% | 55% | |
| 5 | 10% | 10% | 15% | 15% | 50% |

This combines curriculum learning and experience replay. The question is whether progressive complexity beats the same data in random order. The notes connect this to Inzira: prerequisites, progressive complexity, retention, and mastery checks. That analogy still has to be tested in a neural network.

### Mechanism D — Modular specialist adapters

Keep a shared pretrained model, about 3B parameters, frozen. Train separate LoRA adapters:

- Etiology
- Semiology
- EEG report
- Imaging report
- Medication
- Longitudinal

A task router and an evidence-integration step sit above the adapters. The medication adapter can improve without directly editing the semiology adapter. Later questions are adapter composition, routing, and learned mixtures. Related in spirit to mixture-of-experts, but not the same architecture.

The notes say to compare B, C, and D rather than assume one is best. Sequential training with no replay (A) is the version most exposed to forgetting.

## Why a smaller model might be enough

A general model must represent programming, mathematics, history, law, literature, medicine, and other domains. An epilepsy specialist has a narrower intended scope. The relationship is not “smaller domain means a proportionally smaller model.” The specialist still needs general language, anatomy, physiology, pharmacology, genetics, statistics, and reasoning. Epilepsy also intersects other neurological and non-neurological conditions.

The gain comes from concentrating capacity and training on the capabilities that matter.

| Dimension | Possible benefit |
|---|---|
| GPU memory | Easier local deployment |
| Inference speed | Lower latency |
| Operating cost | Cheaper processing of large clinical corpora |
| Privacy | Easier on-premises processing |
| Training | Faster experimentation and adaptation |
| Evaluation | A clearly defined intended scope |
| Maintenance | Update one specialist capability at a time |
| Research accessibility | Experiments that fit an academic lab |

Illustrative 4-bit weight memory from the notes. Runtime memory also includes quantization metadata, KV cache, activations, and framework overhead.

| Parameters | 4-bit weights |
|---|---|
| 0.5B | 0.25 GB |
| 1B | 0.5 GB |
| 3B | 1.5 GB |
| 8B | 4 GB |
| 14B | 7 GB |
| 70B | 35 GB |

The notes’ example: an epilepsy-specific 3B model that matches a 70B model on phenotype extraction and terminology normalization would have about 23 times fewer parameters. That would still be a meaningful result if the larger model remains better at general reasoning.

The stated goal is the smallest model that reliably performs each clinically relevant task, not one small model forced to do every task.

## Two dimensions of training

Knowing a fact is not the same as applying it. Continued pretraining mainly exposes the model to domain language. Supervised fine-tuning teaches competencies. Both can contribute to either column.

| Knowledge | Competency |
|---|---|
| What is epilepsy? | Classify epilepsy types |
| What causes epilepsy? | Differentiate possible etiologies |
| What is seizure semiology? | Extract and interpret seizure manifestations |
| What are epileptiform discharges? | Interpret documented EEG findings |
| What is hippocampal sclerosis? | Integrate structural imaging findings |
| What is drug-resistant epilepsy? | Evaluate documented medication trials |
| What are epilepsy syndromes? | Differentiate syndromes from clinical evidence |

A proposed stage list from the second part of the notes:

| Stage | Name | Content |
|---|---|---|
| 00 | General intelligence | Existing pretrained 0.5B–8B model |
| 01 | Prerequisite medical knowledge | Neuroanatomy, neurophysiology, genetics, pharmacology |
| 02 | Epilepsy foundations | Etiology, pathophysiology, classification, syndromes |
| 03 | Clinical manifestations | Semiology, symptoms, localization, differential diagnosis |
| 04 | Diagnostic evidence | EEG, MRI, PET, SPECT, neuropsychology reports |
| 05 | Therapeutics | Medication, surgery, ablation, neurostimulation |
| 06 | Longitudinal intelligence | Progression, treatment response, outcomes |
| 07 | Integrated specialist competencies | Complex cases, contradictory evidence, uncertainty |

Evaluate new and previous competencies at every stage. The aim is cumulative expertise, not a model that is only good at the latest topic.

## What SESLM is for, in one sentence

It is medical-knowledge intelligence: epilepsy concepts, relationships, classifications, and clinical language tasks. The question it answers is what the machine knows and how well it can apply that knowledge.
