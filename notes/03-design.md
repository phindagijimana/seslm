# Training design in the notes

All mixtures, scores, and size thresholds below are proposals from the planning chat. The chat marked them as hypotheses or simulated illustrations, not experimental results.

## Phase I — Knowledge acquisition

Start from existing pretrained models. Do not train from random initialization.

| Size | Intended use in the notes |
|---|---|
| 350M–500M | Narrow extraction and classification |
| 1B–1.5B | Structured language tasks |
| 3B–4B | Broader specialist capabilities |
| 7B–8B | Higher-capacity comparison |

Continue pretraining on epilepsy literature, guidelines, neuroanatomy, neuroscience, and authorized clinical documents. Keep some general biomedical and language data so the model does not forget.

## Phase II — Twelve competency modules

Training one aspect at a time is attached to this list.

| Module | Knowledge and competencies |
|---|---|
| 01 Neuroanatomy | Structures, anatomical relationships, brain networks |
| 02 Neurophysiology | Neuronal activity, excitability, seizure mechanisms |
| 03 Etiology | Structural, genetic, immune, infectious, and metabolic causes |
| 04 Classification | ILAE terminology, seizure types, epilepsy types |
| 05 Semiology | Symptoms, temporal progression, localization |
| 06 Syndromes | Diagnostic features, age of onset, associated findings |
| 07 EEG | Interpretation of documented electrophysiological findings |
| 08 Neuroimaging | Interpretation of documented MRI and PET findings |
| 09 Pharmacology | Medications, indications, treatment histories |
| 10 Genetics | Gene–phenotype relationships |
| 11 Interventions | Surgery, ablation, neurostimulation |
| 12 Outcomes | Seizure burden, treatment response, prognosis |

Each module gets examples at increasing complexity.

## Phase III — Cognitive complexity

| Level | Name | Example |
|---|---|---|
| 1 | Recognition | What is hippocampal sclerosis? |
| 2 | Relationships | How is hippocampal sclerosis associated with temporal lobe epilepsy? |
| 3 | Classification | Map a clinical description to standardized seizure terminology |
| 4 | Application | Extract findings from a clinical narrative |
| 5 | Evidence integration | Concordance of semiology, MRI, and EEG |
| 6 | Uncertainty and reasoning | Alternatives, contradictions, missing evidence |
| 7 | Longitudinal reasoning | How diagnosis and treatment response evolved |

The research question is whether ordering data by subject and by cognitive difficulty helps.

## Phase IV — Integrated cases

Independent competence at seizure classification and at MRI-report extraction can still fail when both are required. Case types named:

- Concordant findings
- Discordant findings
- Rare epilepsy syndromes
- Missing information
- Differential diagnoses, including non-epileptic events
- Historical diagnoses later revised
- Treatment histories with ambiguous outcomes

The specialist is supposed to learn when not to conclude.

## What a training step looks like

Illustrative semiology example from the notes.

Input: extract and normalize seizure semiology. Narrative: rising sensation in the abdomen, then lip smacking, inability to respond for about 60 seconds.

Target:

```json
{
  "manifestations": [
    "rising epigastric sensation",
    "oroalimentary automatisms",
    "impaired responsiveness"
  ],
  "duration_seconds": 60,
  "localization_hypothesis": "temporal involvement",
  "localization_confirmed": false,
  "additional_evidence_required": [
    "ictal EEG",
    "neuroimaging",
    "clinical evaluation"
  ]
}
```

Supervised fine-tuning in the notes: tokenize the narrative and instruction, predict the response tokens, cross-entropy against those tokens, backpropagate, update parameters, repeat. Standard objective:

L = − Σₜ log Pθ(yₜ | x, y<ₜ)

The notes say this does not prove the model acquired the underlying medical reasoning. That requires tests on unfamiliar cases.

### LoRA form they want available from the start

W_specialist = W_base + BA

W_base stays frozen. A and B learn the modification. Save a checkpoint after every stage and measure how capabilities move.

Their simulated picture of successful cumulative learning, explicitly not a result:

| Stage | Etiology | Semiology | Diagnostics |
|---|---|---|---|
| Base | 45 | 40 | 35 |
| After etiology | 85 | 48 | 40 |
| After semiology | 82 | 87 | 48 |
| After diagnostics | 81 | 85 | 89 |
| After integration | 88 | 90 | 92 |

If earlier scores fall, change the mixture, replay old examples, or use separate adapters. They call the resulting record a machine specialist’s competency record.

## Specialized losses

Proposed, not an established epilepsy recipe:

L_total = L_language + α L_ontology + β L_classification + γ L_retention

| Term | Purpose |
|---|---|
| Language | Generate the specialist response |
| Ontology | Consistent concept representations |
| Classification | Correct clinical categories |
| Retention | Preserve earlier capabilities |

Extra losses need heads, differentiable objectives, or a teacher. For criteria that are not differentiable, the notes suggest constrained decoding, preference optimization, verifiable rewards, or external validation.

## Five ways to use an ontology

| Mechanism | Use |
|---|---|
| Textualization | Turn concepts and relationships into training text |
| Synthetic supervision | Questions and answers from ontology relationships |
| Entity normalization | Map clinical expressions to standard concepts |
| Representation learning | Related concepts get related vectors |
| Constrained reasoning | Retrieve or validate with the ontology at inference |

From one parent–child link they would build several tasks: concept classification, parent–child identification, terminology normalization, relationship prediction, and detection of inconsistent labels.

The ontology should also stay in an external database. A small model does not need to memorize every formal relation if retrieval can return it exactly.

Ontology mechanisms named again under research direction B:

| Mechanism | Example |
|---|---|
| Concept normalization | Map expressions to a phenotype |
| Hierarchical learning | Broad seizure categories before finer ones |
| Relationship learning | Lesions, symptoms, and regions |
| Contrastive examples | Separate clinically similar concepts |
| Synthetic data generation | Cover underrepresented phenotypes |
| Logical consistency | Penalize incompatible labels |
| Knowledge replay | Revisit earlier concepts |
| Competency evaluation | Score every level of the hierarchy |

## Experiment arms

Hypothesis they want tested: structured, ontology-guided training with progressive task complexity and knowledge replay lets smaller models acquire disease-specific competencies more efficiently than conventional domain fine-tuning.

| Group | Strategy |
|---|---|
| A | Pretrained model, no adaptation |
| B | Standard mixed-task fine-tuning |
| C | Sequential topic-based fine-tuning |
| D | Curriculum learning with replay |
| E | Ontology-guided curriculum learning |
| F | Independent specialist LoRA adapters |
| G | Teacher–student distillation |
| H | Distillation plus ontology-guided curriculum |

Hold fixed, as far as possible: token budget, starting checkpoint, data quality, evaluation set, and compute. Run the strategies at multiple sizes.

### What to measure

| Question | Metric |
|---|---|
| How fast is expertise acquired? | Performance per training token |
| Does the model forget? | Backward transfer and forgetting |
| Does anatomy training help semiology? | Forward transfer |
| Does the ontology help granularity? | Hierarchical classification accuracy |
| Can smaller models match larger ones? | Performance versus parameter count |
| Does specialization reduce hallucinations? | Unsupported-claim rate |
| Can the model integrate competencies? | Unseen multi-task cases |
| Is specialization economical? | Performance per GPU-hour and inference cost |

After every stage, score all previous and later competencies. A single final accuracy is described as less informative than that matrix.

### Size hypotheses

Not established thresholds:

| Size | Hypothesized sufficient task |
|---|---|
| 500M | Terminology normalization |
| 1B | Medication extraction, or phenotype extraction in one of the two lists |
| 3B | Detailed phenotyping, or longitudinal summarization in the other list |
| 8B | Complex evidence integration or synthesis |
| Larger | Unfamiliar clinical reasoning |

The function they want to estimate:

specialist performance = f(parameters, data, training strategy, task)

If specialization shifts the curve above general models of the same size, that is the evidence that training design compensated for limited capacity on those tasks.

## Three research directions

**A. Minimum viable medical specialist.** The size sweep above.

**B. Ontology-guided curriculum.** The ontology decides not only the labels but the order of examples. The notes say any benefit of ontology-ordered training is a hypothesis.

**C. Adaptive specialist training.** After each stage, find weaknesses, select or generate examples, fine-tune with replay, and re-evaluate. Draws on curriculum learning, hard-example mining, active learning, and continual learning. Example: strong on structural etiologies, weak on genetic syndromes, so the next round increases genetic-epilepsy examples. The test set must stay independent or the benchmark is overfit. They connect this loop to Inzira: diagnose gaps, deliver targeted material, measure retention, expand competencies.

## Distillation

One experimental mechanism, not the whole contribution.

| Strategy | Advantage | Limitation |
|---|---|---|
| Fine-tune a small pretrained model | Simple and cheaper | Limited by the base representations and the examples |
| Distill a stronger model | Transfers task behavior and possibly reasoning | Can copy teacher errors |
| Domain pretraining plus distillation | Deeper domain adaptation | More expensive |

Preferred initial pipeline in the notes:

pretrained small model → optional epilepsy domain adaptation → verified teacher-generated examples → expert-supervised fine-tuning → independent evaluation

The teacher should see trusted literature and structured knowledge when drafting examples. Do not ask a larger model thousands of epilepsy questions and treat the answers as correct.

## Initial resource envelopes from the notes

Two slightly different envelopes appear. Both assume parameter-efficient adaptation, not full pretraining.

First envelope:

| Resource | Target |
|---|---|
| Base models | 0.5B, 1.5B, 3B, and 8B |
| Epilepsy literature corpus | 10–50 million tokens |
| Curated instruction examples | 5,000–20,000 |
| Expert-annotated clinical examples | 500–1,000 |
| Independent evaluation cases | 300–500 |
| Ontology | EpSO, ILAE terminology, HPO |
| Training | QLoRA, curriculum learning, distillation |
| Hardware | 1–2 GPUs, 24–48 GB each |
| Compute | About 100–500 GPU-hours for an initial suite |
| Time | 3–6 months |

The notes say the bottleneck is expert annotation and evaluation, not GPUs. A study with repeated runs and external validation needs more than this envelope.

Second envelope, attached to the distillation discussion:

| Resource | Target |
|---|---|
| Student models | 0.5B, 1–1.5B, 3B, and 7–8B |
| Teacher models | One or two strong general or medical models |
| Domain corpus | 10–50 million tokens |
| Verified instruction examples | 5,000–20,000 |
| Expert-annotated examples | 500–1,000 |
| Independent evaluation cases | 300–1,000 |
| Hardware | 1–2 GPUs, 24–80 GB |
| Initial experimentation | 2–4 months |

Dataset size should eventually come from learning curves, power, task complexity, and annotation quality, not from these planning targets alone.
