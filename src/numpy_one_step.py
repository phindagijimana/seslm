"""One toy fine-tuning step: forward pass, cross-entropy, gradient, SGD, AdamW, and LoRA.

The numbers printed here are the worked example in FUNDAMENTALS.md.
Vocabulary: 0 = temporal_lobe, 1 = frontal_lobe, 2 = other.
The target token is 0.
"""

import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=120)

X = np.array([1.0, 0.5])
W = np.array(
    [
        [0.2, 0.0],
        [0.0, 0.2],
        [0.1, 0.1],
    ],
    dtype=float,
)
Y = 0
LR = 0.1


def softmax(logits):
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def forward(weight, features):
    logits = weight @ features
    probs = softmax(logits)
    loss = -np.log(probs[Y])
    return logits, probs, loss


def logit_grad(probs):
    grad = probs.copy()
    grad[Y] -= 1.0
    return grad


logits, probs, loss = forward(W, X)
d_logits = logit_grad(probs)
d_w = np.outer(d_logits, X)
w_sgd = W - LR * d_w
_, probs_sgd, loss_sgd = forward(w_sgd, X)

# AdamW, first step, moment buffers start at zero.
beta1, beta2, eps, weight_decay = 0.9, 0.999, 1e-8, 0.01
step = 1
moment = (1 - beta1) * d_w
second = (1 - beta2) * (d_w ** 2)
moment_hat = moment / (1 - beta1**step)
second_hat = second / (1 - beta2**step)
adam_direction = moment_hat / (np.sqrt(second_hat) + eps) + weight_decay * W
w_adam = W - LR * adam_direction
_, probs_adam, loss_adam = forward(w_adam, X)

# LoRA: W stays frozen. A is not orthogonal to x, so both factors receive a gradient.
A = np.array([[0.4, 0.1]])
B = np.array([[0.3], [-0.2], [0.1]])
ba = B @ A
w_eff = W + ba
logits_lora, probs_lora, loss_lora = forward(w_eff, X)
d_eff = np.outer(logit_grad(probs_lora), X)
d_b = d_eff @ A.T
d_a = B.T @ d_eff
a_next = A - LR * d_a
b_next = B - LR * d_b
w_eff_next = W + (b_next @ a_next)
_, probs_lora_next, loss_lora_next = forward(w_eff_next, X)
base_unchanged = np.allclose(W, np.array([[0.2, 0.0], [0.0, 0.2], [0.1, 0.1]]))

# Standard LoRA init: B is zero, so the first step moves B and leaves A unchanged.
b_zero = np.zeros_like(B)
d_eff_zero = np.outer(d_logits, X)
d_a_zero = b_zero.T @ d_eff_zero
d_b_zero = d_eff_zero @ A.T

# Set F1 on region names. frontal_lobe is the unsupported region.
gold = {"temporal_lobe", "hippocampus"}
pred = {"temporal_lobe", "frontal_lobe"}
true_pos = len(gold & pred)
false_pos = len(pred - gold)
false_neg = len(gold - pred)
precision = true_pos / (true_pos + false_pos)
recall = true_pos / (true_pos + false_neg)
f1 = 2 * precision * recall / (precision + recall)

print("logits", logits)
print("probs", probs)
print("loss", loss)
print("d_logits", d_logits)
print("dW", d_w)
print("W_sgd", w_sgd)
print("probs_sgd", probs_sgd)
print("loss_sgd", loss_sgd)
print("moment_hat", moment_hat)
print("adam_direction", adam_direction)
print("W_adam", w_adam)
print("loss_adam", loss_adam)
print("BA", ba)
print("W_eff", w_eff)
print("loss_lora", loss_lora)
print("dA", d_a)
print("dB", d_b)
print("A_next", a_next)
print("B_next", b_next)
print("loss_lora_next", loss_lora_next)
def finite_difference(value, apply_delta):
    """Central difference of the loss with respect to every entry of value."""
    grad = np.zeros_like(value)
    step = 1e-6
    for index in np.ndindex(value.shape):
        plus = value.copy()
        minus = value.copy()
        plus[index] += step
        minus[index] -= step
        grad[index] = (apply_delta(plus) - apply_delta(minus)) / (2 * step)
    return grad


loss_from_w = lambda weight: forward(weight, X)[2]
loss_from_a = lambda factor_a: forward(W + (B @ factor_a), X)[2]
loss_from_b = lambda factor_b: forward(W + (factor_b @ A), X)[2]
if not np.allclose(d_w, finite_difference(W, loss_from_w), atol=1e-8):
    raise SystemExit("weight gradient does not match the finite difference")
if not np.allclose(d_a, finite_difference(A, loss_from_a), atol=1e-8):
    raise SystemExit("LoRA A gradient does not match the finite difference")
if not np.allclose(d_b, finite_difference(B, loss_from_b), atol=1e-8):
    raise SystemExit("LoRA B gradient does not match the finite difference")

print("base_frozen", bool(base_unchanged))
print("gradient_check", "finite difference matches")
print("dA_when_B_zero", d_a_zero)
print("dB_when_B_zero", d_b_zero)
print("set_counts", true_pos, false_pos, false_neg)
print("precision_recall_f1", precision, recall, f1)
