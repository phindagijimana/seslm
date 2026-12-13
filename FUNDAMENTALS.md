# What the training loop, the experiment, and the labels use

Learn these three groups before the QLoRA runs. Group 1 is the arithmetic inside one fine-tuning step. Group 2 is what each experiment arm compares. Group 3 is how an epilepsy label is defined, so a row can be built and scored without inventing a diagnosis.

Phase 1, the concept table called EpiKnowledge, can be built while group 1 is being learned. QLoRA waits until the NumPy step in this file can be recomputed and each number explained. The operating plan for data and run order is `SESLM_public_plan.md`. This file is the study note for that plan.

The allowed claim, after a run, is agreement with the public source labels on the v2 hash. It is agreement with Semio2Brain region columns, Swansea annotation spans, SZFreqExtract frequency fields, and, once the v2 split exists, EPIO and HPO ids. It is a claim an epileptologist has not yet reviewed.

## 1. Before any training

These are the operations inside one fine-tuning step. The worked numbers come from `src/numpy_one_step.py`. Run that file to recompute them. The gradient there matches a central finite difference.

### Vectors, matrices, and one product

A vector is a list of numbers. A matrix is a table of numbers. In this project a weight matrix `W` maps an input vector `x` to a vector of scores, one score per next-token candidate:

```text
z = W x
```

`W` has one row per candidate and one column per input feature. Row `i` dotted with `x` is the score `z_i`.

The toy uses two features and three candidates. The candidates stand for region-name pieces the real model would represent as token ids: 0 = `temporal_lobe`, 1 = `frontal_lobe`, 2 = `other`. The target is token 0.

```text
x = [1.0, 0.5]

W = [ 0.2  0.0 ]
    [ 0.0  0.2 ]
    [ 0.1  0.1 ]

z = [0.20, 0.10, 0.15]
```

`z_0 = 0.2·1.0 + 0.0·0.5 = 0.20`. The same product, at full size, is what Qwen3 does with every projection matrix. A LoRA update replaces that matrix with `W + BA`, derived in section 2. The base `W` stays where it is. The step writes `A` and `B`.

### Next-token probability

A causal language model assigns a probability to the next token given every token already seen:

```text
P(token | previous tokens)
```

Training on an instruction row stacks the prompt and then the target JSON. Each target token is predicted from the prompt plus the target tokens that precede it. The prompt tokens are read. The loss is applied only to the target JSON tokens, which is the rule in the public plan.

The local Qwen3 tokenizer turns this target

```text
{"regions":["temporal_lobe"]}
```

into eight tokens:

| Token id | Piece |
|---:|---|
| 4913 | `{"` |
| 57708 | `regions` |
| 36799 | `":["` |
| 3888 | `temp` |
| 9819 | `oral` |
| 5560 | `_lo` |
| 1371 | `be` |
| 92446 | `"]}` |

The string `temporal_lobe` is four tokens, `temp` + `oral` + `_lo` + `be`. The model is trained on those ids. The scorer decodes the generated ids back to text, parses the JSON, and compares region names. Character match on the prose field Reported Localisation is left out of the score.

### Softmax and cross-entropy

The scores `z` are turned into probabilities by softmax. Subtracting the largest score first keeps the exponentials in range. It does not change the probabilities.

```text
p_i = exp(z_i) / sum_j exp(z_j)
```

For `z = [0.20, 0.10, 0.15]`:

```text
exp(z - 0.20) = [1, 0.904837, 0.951229]
sum           = 2.856067
p             = [0.3501, 0.3168, 0.3331]
```

Cross-entropy is the loss on the correct token `y`:

```text
L = -log(p_y) = -log(0.3501) = 1.0494
```

A probability near 1 gives a loss near 0. A probability near 0 gives a large loss. In the real run this loss is averaged over the target-JSON tokens. Training loss and the reported score stay different. The loss is this number. The reported score is set F1 or field F1.

### Why a wrong answer moves a weight

One row of `W` is a linear neuron: a weighted sum of the features, with no extra activation before the softmax. The activation that enters the loss is the softmax probability. Qwen3 uses a different activation inside the feedforward block, SiLU, on the same kind of weighted sum. The gradient story is the one below.

The derivative of softmax cross-entropy with respect to the scores is

```text
dL/dz = p - one_hot(y) = [-0.6499, 0.3168, 0.3331]
```

The correct score is pushed up, because its entry is negative and the update subtracts the gradient. Every other score is pushed down. The weight gradient is the outer product of that vector with the input:

```text
dL/dW = (dL/dz) x^T

dL/dW = [ -0.6499  -0.3249 ]
        [  0.3168   0.1584 ]
        [  0.3331   0.1665 ]
```

Entry `(i, j)` equals `(dL/dz)_i · x_j`. A feature that was present (`x_j` large) gets a larger update on the rows the loss wants to change. A feature that was zero would not move those weights. That is the whole of “a wrong answer moves a weight”: the loss names which score was too low, and the input names which weights produced it.

### Gradient descent and AdamW

Gradient descent takes one step against the gradient. With learning rate `0.1`:

```text
W_new = W - 0.1 · dL/dW

W_new = [  0.2650   0.0325 ]
        [ -0.0317   0.1842 ]
        [  0.0667   0.0833 ]
```

The probability of the correct token rises from 0.3501 to 0.3783. The loss falls from 1.0494 to 0.9720.

AdamW is the optimizer the QLoRA run will log. It keeps a running average of the gradient and of the squared gradient, corrects those averages for starting at zero, steps by the ratio, and shrinks the weights by a decay term:

```text
m_t = β1 m_{t-1} + (1-β1) g_t
v_t = β2 v_{t-1} + (1-β2) g_t^2
mhat = m_t / (1 - β1^t)
vhat = v_t / (1 - β2^t)
θ    = θ - lr · ( mhat / (sqrt(vhat) + ε) + λ θ )
```

The toy uses `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`, `λ = 0.01`, `lr = 0.1`, and starts `m` and `v` at zero. On step 1, `mhat` equals the gradient and `vhat` equals the squared gradient, so `mhat / sqrt(vhat)` equals the sign of the gradient. Weight decay then adds `λ W`. The direction printed by the script is

```text
[ -0.998  -1.000 ]
[  1.000   1.002 ]
[  1.001   1.001 ]
```

The loss after that step is 0.8650. Later steps remember earlier gradients in `m` and `v`, so the direction stops being a pure sign. The training log records the learning rate, `β1`, `β2`, `ε`, and the decay actually used. The toy values are for the check. They are not the run config.

### Train, dev, and test

| Split | Role in this project |
|---|---|
| Train | Rows whose target tokens produce the gradient |
| Dev | Chooses the prompt. Watches whether the score rises while the loss falls |
| Test | The hashed file. Scored once, with the prompt already chosen |

Overfitting is a falling training loss together with a falling dev score. The model has fit the train rows and lost the held-out rows. Freezing EpiBench before training is what makes that visible. If the prompt were chosen on the test hash, the test score would measure that search as well as the model.

v1 is already frozen. Its hash file covers the three v1 test JSONL files. v1 stays on disk and is not the training mixture. v2 gets its own directories and its own hash. Training reads the bench only through the scoring script.

### Tokenization and embeddings

The model reads a sequence of integer ids. The embedding matrix has one row per vocabulary item. For these checkpoints the vocabulary size is 151,936. Looking up an id is selecting that row. The selected rows are the vectors that later matrices multiply.

Qwen3 marks chat turns with `<|im_start|>` (id 151644) and `<|im_end|>` (id 151645). The chat template in `tokenizer_config.json` includes `enable_thinking`. Phase 3 turns thinking off, so the continuation that is scored is the JSON rather than a reasoning trace. The same prompt is used for every size. Dev is where that prompt is frozen.

| Checkpoint | Layers | Hidden size | Intermediate | Attention heads | Key/value heads | Embedding tied to the output |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B` | 28 | 1024 | 3072 | 16 | 8 | yes |
| `Qwen3-1.7B` | 28 | 2048 | 6144 | 16 | 8 | yes |
| `Qwen3-4B` | 36 | 2560 | 9728 | 32 | 8 | yes |
| `Qwen3-8B` | 36 | 4096 | 12288 | 32 | 8 | no |

Head dimension is 128 on all four. The feedforward activation is SiLU. Normalization is RMSNorm with `ε = 1e-6`. Weights on disk are bfloat16.

### The check

Recompute `src/numpy_one_step.py` without PyTorch. You are ready for group 2 when you can point at the printed arrays and say:

- `z` is `W x`.
- `p` is the softmax of `z`, and the loss is `-log p` at the target index.
- `dL/dz` is `p` with 1 subtracted at the target index.
- `dL/dW` is that vector times `x`, and one SGD step subtracts `lr` times it.
- On the first AdamW step the direction follows the sign of the gradient, plus the decay term.
- In the LoRA block, `W` is unchanged and `A` and `B` move.

## 2. Before Phase 4

You do not need to derive attention from scratch. You do need to know what each arm is comparing. Arms A–D are the ones that run first. Arms E–H wait until A–D have a size curve.

### A transformer block, and which matrices LoRA adapts

One Qwen3 layer, named as in `model.safetensors` for layer 0, does this:

1. RMSNorm on the incoming vector (`input_layernorm`).
2. Attention. Queries, keys, and values are linear maps `q_proj`, `k_proj`, `v_proj`. Queries and keys pass through their own RMSNorms, `q_norm` and `k_norm`. Attention mixes tokens. The mixture is projected by `o_proj` and added back to the incoming vector. That add is the residual connection.
3. RMSNorm again (`post_attention_layernorm`).
4. A feedforward block: `gate_proj` and `up_proj`, combined with SiLU, then `down_proj`. The result is added back through a second residual connection.

Grouped-query attention is why there are fewer key/value heads than query heads. The same idea holds at every size in the table above.

LoRA is applied to the seven projection matrices:

```text
self_attn.q_proj, k_proj, v_proj, o_proj
mlp.gate_proj, up_proj, down_proj
```

The RMSNorm scales, the token embedding, and, on the 8B model, the separate output projection stay frozen unless a later config names them. The run log will list the modules, the rank, and the scaling before any step is taken.

### Pretraining and supervised fine-tuning

Stage 00 is the downloaded Qwen3 checkpoint with no weight update. That checkpoint is already the product of pretraining: next-token prediction on a large general corpus, followed by the publisher’s own instruction tuning. Phase 3 scores that checkpoint.

Two further jobs are different from each other.

| Job | What is predicted | Where it sits in the plan |
|---|---|---|
| Continued pretraining | The next token of an open article | Optional ablation. Open articles only, deduplicated. It is a separate run from the default |
| Instruction tuning | The target JSON of a v2 train row | The default Phase 4 job. Loss on the target tokens |

Stage 00 being a finished checkpoint means Phase 4 starts from those weights. It does not train a model from random initialization.

### Forgetting and replay

Arm C trains the curriculum stages in order and leaves each stage behind. Arm D uses the same order and, at later stages, mixes back a slice of the earlier epilepsy tasks in this mixture. The slice is Semio2Brain, Swansea, SZFreq train, and v2 ontology. It is those tasks. MedQA, MedMCQA, and a general chat corpus are outside the slice.

After every stage the scorer runs on every competency, including competencies that stage did not train. A drop on an earlier competency is the forgetting measurement. Arm C is the control that shows the drop. Arm D is the run that asks whether replay reduces it. Arm C is started after arms A, B, and D exist.

### A shuffled mixture and a weighted loss

Arm B shuffles the v2 train rows and trains on that mixture at 1.7B and 8B. The loss on a batch is a weighted sum of the per-row cross-entropies. If one task has many more rows than another, an equal weight per row lets the larger task set the gradient. The log records the row count of each task and the weight applied to each task. Those weights are chosen when the run is configured, and they are part of what makes arm B comparable to arm D. Both arms see the same rows. The order and the replay differ.

### LoRA and QLoRA

For a frozen base matrix `W` and two small factors,

```text
W_eff = W + B A
```

`W` is `d_out` by `d_in`. `A` is `r` by `d_in`. `B` is `d_out` by `r`. The rank `r` is far smaller than `d_in` and `d_out`, so the number of trained numbers is `r · (d_in + d_out)` per adapted matrix.

The toy uses `r = 1`, `d_in = 2`, `d_out = 3`:

```text
A = [ 0.4  0.1 ]
B = [ 0.3 ]
    [-0.2 ]
    [ 0.1 ]

BA = [  0.12   0.03 ]
     [ -0.08  -0.02 ]
     [  0.04   0.01 ]
```

The loss at `W + BA` is 0.9524. The gradients are

```text
dL/dA = [ -0.2065  -0.1032 ]
dL/dB = [ -0.2764 ]
        [  0.1254 ]
        [  0.1509 ]
```

They follow from the chain rule, and the script checks them by finite difference:

```text
dL/dA = B^T (dL/dW_eff)
dL/dB = (dL/dW_eff) A^T
```

One SGD step with learning rate 0.1 writes

```text
A = [ 0.4206  0.1103 ]
B = [  0.3276 ]
    [ -0.2125 ]
    [  0.0849 ]
```

and leaves `W` equal to the matrix in section 1. The loss falls to 0.9350.

The usual initialization sets `B` to zero and draws `A` at random, so the adapted model starts equal to the base. With `B = 0`, the script’s second print shows `dL/dA = 0` and a nonzero `dL/dB`. The first step therefore writes `B`. Later steps write both.

QLoRA stores the frozen `W` in 4-bit form, dequantizes it for the product `W x`, and keeps `A`, `B`, and their AdamW state in higher precision. The base files under `models/` are not rewritten. Rank, the LoRA scaling, the target module names, the learning rate, the quantization, the token count, and the GPU-hours go in the run log.

### The recipe that stays fixed

The epilepsy papers answer a different question from this size curve. Their task definitions and splits are already in the public plan. Their optimizer numbers are not the run.

EpiSemoLLM (medRxiv, 28 October 2024) fine-tuned Mistral-7B-Instruct-v0.3 with LoRA on 765 private semiology–zone pairs and held out 100. The published settings are 2 epochs, learning rate `3e-5`, sequence length 512, weight decay `0.001`, warmup ratio `0.03`, rank 16, and alpha 32. The adapted matrices are not named. Rank 16 and alpha 32 are the starting adapter here, because that shape is what they published and it is a standard LoRA width. The learning rate `3e-5` stays with their full-precision Mistral run. On a 4-bit Qwen3 the new branch needs a larger step, or the dev score stays flat.

SZFreqExtract tuned BERT taggers with a 100-trial search, and fine-tuned Llama-2-70B at rank 64, alpha 32, learning rate `1e-3`, batch 4, and 8 epochs. Those settings belong to a token-tagging encoder and to a 70B LoRA run. Learning rate `1e-3` is high enough to destabilize Qwen3 QLoRA. Rank 64 changes the fraction of a 0.6B model that moves, relative to an 8B model, so the four sizes would no longer be one comparison. The piece kept from that paper is the published frequency split and the structured frequency field.

One recipe is used for every Qwen3 size and for arms B, C, and D. Phase 3 is scored first. Then, on v2 dev and only at 1.7B, two short runs try learning rates `1e-4` and `2e-4`, with rank 16, alpha 32, about 2 epochs, loss on the target JSON, and the seven projection matrices. The learning rate with the higher dev set F1 or field F1 is frozen. Sequence length follows the v2 letters. Stopping uses that dev score. Weight decay is `0.01` and the warmup ratio is `0.03`. The effective batch is whatever fits on the GPU, and it is held fixed across sizes. A wide search is left out so the dev split can still choose the prompt and this one learning rate.

The first trained sizes are 1.7B and 8B, arms B and D. The 0.6B and 4B runs wait until those four runs are stable. Arm A is the Phase 3 table: the same four checkpoints, thinking off, no weight update.

### Distillation

Arms G and H use a larger model as a teacher. A teacher draft may be added to the train inputs. A sample of drafts is checked against the source label. Drafts that have been checked can enter the train pool. The test set contains source labels only. These arms wait until A–D have a size curve.

### The score

Precision is the share of predicted labels that are in the gold set. Recall is the share of gold labels that were predicted. F1 is their harmonic mean:

```text
precision = tp / (tp + fp)
recall    = tp / (tp + fn)
F1        = 2 · precision · recall / (precision + recall)
```

For one semiology row, gold `{temporal_lobe, hippocampus}` and prediction `{temporal_lobe, frontal_lobe}`:

| Count | Value | Which names |
|---|---:|---|
| True positive | 1 | `temporal_lobe` |
| False positive | 1 | `frontal_lobe` |
| False negative | 1 | `hippocampus` |

Precision, recall, and F1 are all 0.5. The false positive is the unsupported region: a name the source row did not mark. The log keeps that count beside F1. A model can raise recall by naming extra regions, and the false-positive count shows that.

The hierarchy is reported as a second number, not as a substitute for the region set. If the gold lobe set is `{temporal}` and the prediction is `{temporal}`, the lobe F1 is 1 while the region F1 stays 0.5, because `hippocampus` is still missing. Macro average means: compute F1 for each top-level lobe, then average the lobes with equal weight. Temporal-lobe articles are the majority of the semiology rows, so an average taken over rows would mostly describe that lobe. The macro average gives the smaller lobes their own number.

| Task | Reported score | Left out of the score |
|---|---|---|
| Semiology | Set F1 on region column names, then the macro average over top-level lobes | The certainty sentence, and character match on Reported Localisation |
| Swansea letters | Field F1 on the annotated diagnosis, seizure type, drug, investigation, cause, and frequency. One letter is one unit | Any field the annotation file does not mark |
| SZFreqExtract | The structured frequency field, on their test file | Their test rows as training data |
| Ontology, v2 only | Set F1 on parent ids, and set F1 on synonym strings | Parent-label text when the id is wrong. The v1 ontology test |

A parent label that matches while the parent id is wrong does not add credit. Abstention is scored where the source marks the field unknown or absent. v1 dropped semiology rows with no localization, so an abstention rate on v1 semiology is empty of meaning. Dev chooses the prompt. Each test hash is scored once.

### Curriculum

Curriculum here is the order of examples and the replay mixture. The block structure stays the Qwen3 block.

| Stage | Material |
|---|---|
| 00 | No update. The Phase 3 checkpoint |
| 01 | v2 ontology, after native EPIO synonyms are in train |
| 02 | Swansea diagnosis, seizure type, and cause |
| 03 | Semio2Brain region names |
| 04 | Swansea investigations. EEG and MRI pixels stay out |
| 05 | Swansea prescriptions. Patient-level drug response stays out |
| 06 | Swansea frequency and SZFreqExtract train rows |
| 07 | Items the source annotations already mark unknown, absent, or multi-label |

## 3. Alongside the data

This group is learned while EpiKnowledge and the v2 files are built. It does not replace the NumPy check.

### ILAE seizure and epilepsy classification

The ILAE 2017 operational classification is the vocabulary the ontology parents and any future classification rows have to respect.

A seizure is classified by onset:

- Focal onset, then aware or impaired awareness, then a motor or non-motor descriptor. A focal seizure can become focal to bilateral tonic-clonic.
- Generalized onset, motor or non-motor.
- Unknown onset, motor or non-motor, or unclassified when the description does not support a class.

An epilepsy is classified along three axes that can be filled to different depths:

- Type: focal, generalized, combined generalized and focal, or unknown.
- Etiology, more than one of which can apply: structural, genetic, infectious, metabolic, immune, or unknown.
- Syndrome, when a defined syndrome fits.

The files in `data/ilae/` are prose extracts. They have no indented parent-child pairs that the builder could turn into rows, so no classification pairs are guessed from them. A classification row exists only when a source file already marks the class. Swansea diagnosis and seizure-type spans are that kind of source. A label the annotation file leaves blank stays blank.

### Seizure semiology and what “only suggestive” means

Semiology is the set of signs during the seizure, as a paper reported them. Semio2Brain v1.2.3 stores, for each reported description, a count in each of 103 region columns and a prose localization. The scored target is the set of region column names with a count. The prose stays in the file and is not an exact-match field.

There is no certainty column in the source. Every target carries the same sentence:

```text
source association, not a confirmed zone for a new patient
```

That sentence is what “only suggestive” means in this dataset. The region count is an association recorded by the Semio2Brain authors from the literature. It is not a confirmed epileptogenic zone for a new patient, and it is not scored as one. The sentence itself is left out of F1 so that copying it cannot raise the score.

Sixty-one normalized semiology strings appear in more than one split, with different region targets. Those rows stay. The article, not the string, is the split unit.

### What an ontology is

A concept is an id plus a preferred label. A parent is the id of a broader concept linked by an is-a relation. A synonym is another string for the same id. EPIO supplies epilepsy concepts. Native EPIO ids are the ones on `fraunhofer.de`. HPO supplies phenotype concepts. The concept table built in Phase 1 has the columns id, label, parent, synonyms, source, and source version. Later targets use these ids.

v1 ontology is the record of the first build, and it is the wrong training split. Test was filled first, and classes that had both a parent and a synonym were taken first, so native EPIO synonym rows are 0 in train, 28 in dev, and 50 in test. A model cannot have learned those synonyms from v1 train. v2 puts native `fraunhofer.de` synonym rows into train, into dev, and into test, and keeps each concept id in one split. Ontology training starts after that split exists. The v1 hash is left untouched.

### How a paper, a patient, and a letter define a split

Leakage is a test item whose source unit was also in train. The unit differs by source.

| Source | Unit that stays in one split | What training may use |
|---|---|---|
| Semio2Brain | The Reference article. Every row from that article moves together | Train articles only |
| Swansea 200 letters | The whole letter | Letters held out of dev and test |
| SZFreqExtract | Their published segment split | `train_set.xlsx` and `augmented_set.xlsx`. Their validation file is dev. `test_set.xlsx` is scored and is never trained on |
| EPIO and HPO, v2 | The concept id | Native synonym concepts allocated across train, dev, and test |

A shared graph edge is a different fact from a shared id. A test concept whose parent was a train concept can still be reported as memorization of the graph. It is not, by itself, a failed id split. The v2 leakage file records shared ids, shared articles, shared letters, and shared segments. Near-duplicate wording is described there when it is found, as with the 61 semiology strings.

SZFreqExtract is downloaded only after a license row exists. The data README names columns and does not name a license. Swansea letters are CC BY 4.0 and still need their own row in `data/licenses/LOG.md` before conversion.

## When group 1 is solid

QLoRA is ready to be configured, on a machine with a GPU, when all of these are true:

1. `python3 src/numpy_one_step.py` has been rerun, and the loss, the gradient, the SGD step, the first AdamW step, and the LoRA step can be explained from the printout.
2. The seven projection names in section 2 can be pointed at in the weight file, and the frozen base can be described as `W + BA`.
3. The v2 hash and the v2 leakage check exist, v1 `HASHES.txt` still matches, and the prompt was frozen on v2 dev.
4. The Phase 3 table has a row for each of the four sizes on each v2 task.
5. The Phase 4 recipe is the one in `SESLM_public_plan.md`: rank 16, alpha 32, the seven projections, and the learning rate chosen on v2 dev at 1.7B between `1e-4` and `2e-4`. Task weights and the replay slice are written in the run log before the first update.

Until then, the work that can proceed is EpiKnowledge and the v2 build: the concept table, the Swansea conversion after its license row, the SZFreq conversion after its license row, and the ontology split that puts native EPIO synonyms in train.
