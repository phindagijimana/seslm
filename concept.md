# Concepts inside one QLoRA step

Training here is one repeated step. A frozen Qwen3 already turns the text so far into a score for every possible next token. We add a small correction to a few of its matrices so the tokens of the recorded JSON become more likely. The learning rate is the size of that correction. Dev still has to pick which of the two sizes works.

The arithmetic below is the toy in `src/numpy_one_step.py`. Recompute that file to see the same numbers. Three candidates stand in for tokens: `temporal_lobe`, `frontal_lobe`, and `other`. The correct one is the first. The operating recipe is in `SESLM_public_plan.md`. The longer study note, including the epilepsy labels, is `FUNDAMENTALS.md`.

## A weight is a table of scores

An input vector `x = [1.0, 0.5]` is multiplied by a matrix `W`. Each row of `W` is one candidate. The products are the scores `z = [0.20, 0.10, 0.15]`. The real model does this same product inside every projection, with thousands of rows instead of three.

```text
x = [1.0, 0.5]

W = [ 0.2  0.0 ]
    [ 0.0  0.2 ]
    [ 0.1  0.1 ]

z = W x = [0.20, 0.10, 0.15]
```

## Softmax turns scores into a probability

Exponentiate each score and divide by the total. Subtracting the largest score first keeps the exponentials in range and does not change the result.

```text
p_i = exp(z_i) / sum_j exp(z_j)
p   = [0.3501, 0.3168, 0.3331]
```

The correct token currently gets about a 35% chance. Softmax always produces positive numbers that add to 1. Raising the correct score and lowering the others is what moves that chance toward 1.

## Cross-entropy is how surprised the model was

The loss on the correct token is

```text
L = -log(p_correct) = -log(0.3501) = 1.0494
```

If the model had assigned probability 1, the loss would be 0. If it had assigned a probability near 0, the loss would be large. On a real row this is averaged over every token of the target JSON. The prompt is read, and those prompt tokens are masked, so a wrong guess about the instruction does not move the weights. Only a wrong guess about the label does.

That JSON is the source annotation already in the file. For `{"regions":["temporal_lobe"]}` the tokenizer splits it into eight pieces, and `temporal_lobe` itself is four of them: `temp`, `oral`, `_lo`, `be`. The model is trained on those ids. The scorer later decodes the ids, parses the JSON, and computes set F1. The loss and the F1 are different numbers. The loss trains the step. The F1 decides whether the step was worth keeping.

## The gradient says which weights caused the surprise

For softmax cross-entropy the derivative of the loss with respect to the scores is `p` with 1 subtracted on the correct token:

```text
dL/dz = [-0.6499, 0.3168, 0.3331]
```

The correct score is too low, so its entry is negative. An update subtracts the gradient, which raises that score and lowers the other two. Multiplying that vector by the input tells you which entries of `W` to change. A feature that was present in `x` gets a larger change. A feature that was zero does not.

```text
dL/dW = (dL/dz) x^T
      = [ -0.6499  -0.3249 ]
        [  0.3168   0.1584 ]
        [  0.3331   0.1665 ]
```

## The learning rate is how far to step

Plain gradient descent writes `W_new = W - lr · gradient`. In the toy, `lr = 0.1` moves the correct probability from 0.3501 to 0.3783 and the loss from 1.0494 to 0.9720. A smaller rate takes more steps to move the same distance. A larger rate can step past the useful values and make the next loss worse.

`1e-4` and `2e-4` are the two step sizes on the real adapter. `3e-5` is the step EpiSemoLLM used for a full-precision LoRA, and it is small for a new branch on 4-bit Qwen3. `1e-3` is the step used on a 70B LoRA, and it is large enough to throw this adapter off. Dev F1, not the loss, picks between the two rates in the current pair. The mean is semiology set F1, Swansea field F1, parent set F1, and synonym set F1. A tie within `0.0001` keeps `1e-4`.

## AdamW remembers the recent direction and also shrinks the weights

AdamW keeps two running averages. `m` is a smoothed gradient, with momentum `β1 = 0.9`, so the direction persists across steps. `v` is a smoothed square of the gradient, with `β2 = 0.999`, so coordinates that have been jumping get a smaller step. The update divides `m` by the square root of `v`:

```text
m_t   = β1 m_{t-1} + (1-β1) g_t
v_t   = β2 v_{t-1} + (1-β2) g_t^2
mhat  = m_t / (1 - β1^t)
vhat  = v_t / (1 - β2^t)
θ     = θ - lr · ( mhat / (sqrt(vhat) + ε) + λ θ )
```

On the first step both averages start at zero, so `mhat / sqrt(vhat)` is just the sign of the gradient. Weight decay then adds `λ · θ` inside the same step, with `λ = 0.01`. Each trained number is pulled slightly toward zero on every update, which keeps a small adapter from growing without bound. Epsilon `1e-8` only stops the division when `v` is still tiny. In the toy this first AdamW step drops the loss from 1.0494 to 0.8650. Those betas and that epsilon are the standard AdamW values. They are not being searched. EpiSemoLLM used weight decay `0.001`. This recipe uses `0.01`.

## Warmup and decay change the learning rate on a schedule

For the first 3% of optimizer steps the rate climbs from near zero up to the chosen value, so the early averages in AdamW are not built from a full-size step. After that the rate falls in a straight line back to zero by the last step. The 3% fraction is the warmup ratio. The straight-line fall afterward is the ordinary linear schedule. It was not taken from an epilepsy paper.

## Gradient clipping caps one wild example

If the gradient vector is longer than length 1, it is shrunk back to length 1 before the step. The direction stays the same. One odd letter cannot take a step many times larger than the rest. The cap of `1.0` is the usual default. It is fixed, not tuned.

## A batch is an average, and accumulation is how that average fits

The gradient of one row is noisy. Averaging eight rows before calling AdamW is an effective batch of 8. The 24 GB slice holds one row at a time, so the loop adds eight gradients and then takes one step. Later sizes keep this 8, so a difference in score is not a difference in batch size.

## An epoch is one pass through the training rows

The rows are shuffled, then seen once. Two epochs means two passes, which is the starting budget. Dev is scored after pass 1 and after pass 2. The checkpoint with the higher dev F1 is kept, even if the training loss was still falling at the end of pass 2. A falling loss with a falling dev score means the adapter has fit the training rows and gotten worse on the held-out rows.

## Train, dev, and test are three different jobs

Train rows produce the gradient. Dev chooses the prompt and the learning rate. Test is the hashed file and is scored once, after those choices are frozen. Choosing on the test file would make the test score measure the search as well as the model.

## LoRA trains a thin correction instead of W

The product becomes `(W + BA) x`. `W` stays frozen. `A` and `B` are the only new matrices. If `W` is `d_out` by `d_in`, then `A` is `r` by `d_in` and `B` is `d_out` by `r`. The rank `r` is the width of that bottleneck. Rank 16 means the correction is built from 16 directions. The number of trained values in one matrix is `16 · (d_in + d_out)`, which is why Qwen3-1.7B has about 17.4 million trainable numbers, 1% of the model.

Alpha is 32. The correction is scaled by `alpha / r = 2`, so the branch is twice as strong as the raw product `BA`. The same rank at 0.6B and at 8B keeps the adapter the same width. A rank of 64 would be a much larger share of the small model than of the large one.

The toy uses rank 1. With

```text
A = [ 0.4  0.1 ]
B = [ 0.3, -0.2, 0.1 ]
```

the loss at `W + BA` is 0.9524. One step of learning rate 0.1 moves `A` and `B` and leaves `W` unchanged. The loss falls to 0.9350.

## B starts at zero, so step 0 is the original Qwen3

The usual initialization draws `A` at random and sets `B` to zero. Then `BA` is zero and the model at step 0 matches the downloaded checkpoint. With `B = 0`, the gradient of `A` is also zero, so the first step writes `B` only. Later steps write both. The smoke run checked that `B` was still zero before the first update.

## The seven matrices are the ones that mix information

In each layer the model does four things:

1. Normalize the incoming vector (`input_layernorm`).
2. Build queries, keys, and values (`q_proj`, `k_proj`, `v_proj`), mix tokens, and project that mixture back (`o_proj`). Add the result to the incoming vector.
3. Normalize again (`post_attention_layernorm`).
4. Run a feedforward block (`gate_proj` and `up_proj`, combined with SiLU, then `down_proj`) and add that result back.

LoRA sits on those seven multiplications: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. The normalization scales, the token embedding, and the separate 8B output head are left as they were. Queries and keys also pass through their own small normalizations, `q_norm` and `k_norm`, which stay frozen.

## QLoRA stores the frozen W in 4 bits

The base weights are packed as NF4, with a second quantization on the scale constants, and unpacked to bfloat16 only for the product `W x`. `A`, `B`, and their AdamW averages stay in higher precision. The files under `models/` are not rewritten. Both learning rates use this packing, so the thing that differs between the two jobs is the step size.

## Dropout is off

Dropout would randomly zero pieces of the activation during training and put them back at scoring time. Setting it to zero means every step sees the full activation. It is fixed, not tuned.

## What the current pair is allowed to change

| Piece | Value in this pair | What fixes it |
|---|---|---|
| Learning rate | `1e-4` or `2e-4` | Dev F1 at 1.7B only |
| Loss | Cross-entropy on the target JSON | The task is to emit the source label |
| Rank, alpha | 16, 32 | Same adapter width at every size |
| Matrices | The seven projections | The multiplies that mix tokens |
| Weight decay | `0.01` | AdamW's shrink term for this recipe |
| Warmup | `0.03`, then a linear fall to zero | Early AdamW averages, then a quiet ending |
| Epochs | 2, keep the better dev checkpoint | A starting budget, stopped on dev F1 |
| Effective batch | 8 | What fits on the 24 GB slice |
| Sequence length | The measured rows, up to 1,407 tokens | A 512 cap would cut a letter |
| Quantization | 4-bit NF4, double quant, bfloat16 compute | QLoRA, shared by both rates |
| Dropout | 0 | Held fixed |
| Gradient clip | 1.0 | Held fixed |
