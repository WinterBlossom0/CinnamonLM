# Looped Canon-Peri Transformer (LCP-32)

## Summary

LCP-32 is a decoder-only Transformer of width 32 (twice the reference width) with 4 unique blocks. They run as 10 block applications: a prelude block, a shared group of 2 blocks looped 4 times, and a coda block. Each block has a short causal convolution with residual ("Canon layers" A, B, C), per-head RMS-normalized queries and keys with RoPE, a per-head sigmoid gate on the attention output, a SwiGLU MLP, and RMSNorm on the input and the output of each sublayer (Peri-LN). Each loop step has its own norm gains. Input and output embeddings are tied, and a tanh soft-cap bounds the output logits. The reference puts its 68k parameters into an 18-layer stream only 16 wide: 4-dimensional heads, a rank-16 output head over 512 tokens, and 2,048 position-embedding parameters. I expect LCP-32 to win because it doubles the width (rank-32 output head, 8-dimensional heads), gets its depth back by reusing weights, which costs compute but no parameters, and spends a small share of the parameters (3.8 %) on local token mixing. Each of these three changes has published evidence of lower loss at a fixed parameter count. The data is about 36,000 tokens per parameter, so the model is limited by capacity, not by data, and extra compute per parameter is the useful lever.

## Specification

Notation: B = batch, T = length (≤ 128), d = 32, H = 4 heads, h_d = 8 (head size), f = 80 (MLP hidden size), V = 512. `RMSNorm_g(x) = x / sqrt(mean_last_dim(x²) + 1e-6) ⊙ g`, where g is a learned gain over the last dimension. No layer has a bias. No dropout.

**Hyperparameters**

| name | value |
|---|---|
| width d | 32 |
| heads H × head size h_d | 4 × 8 |
| MLP hidden f (SwiGLU) | 80 |
| unique blocks | 4: prelude P, shared S1 and S2, coda C |
| loop count r | 4 |
| application schedule | P, S1, S2, S1, S2, S1, S2, S1, S2, C (10 applications) |
| Canon kernel | 4 (current token + 3 previous tokens) |
| RoPE base | 10000, applied to all 8 dimensions of each head (half-split pairing) |
| attention | global causal, scale 1/sqrt(h_d) |
| logit soft-cap c | 30 |
| RMSNorm eps | 1e-6 |
| embeddings | tied (output head = token-embedding matrix) |

**Embedding.** `E ∈ R^{512×32}`. `x_0 = RMSNorm_{g_emb}(E[ids])`, shape (B, T, 32).

**Canon layer** (channels m, weight `w ∈ R^{m×4}`): `Canon(u)_t = u_t + Σ_{i=0..3} w[:, i] ⊙ u_{t−i}`, with `u_{t−i} = 0` for t−i < 1 (zero padding at the start of the block). It is causal and has a residual path.

**Block application k** (block weights shared between applications of the same block; norm gains `g^k_{ai}, g^k_{ao}, g^k_{mi}, g^k_{mo} ∈ R^32` owned by application k):

1. `a = Canon_A(RMSNorm_{g^k_ai}(x))`, shape (B, T, 32), Canon_A has m = 32.
2. `[q, k, v] = Canon_B(a W_qkv)`, `W_qkv ∈ R^{32×96}`, Canon_B has m = 96. Split into q, k, v, each (B, T, 4, 8), then move heads first: (B, 4, T, 8).
3. `q = RoPE(RMSNorm_{γ_q}(q))`, `k = RoPE(RMSNorm_{γ_k}(k))`. The RMSNorm runs over the 8 head dimensions. `γ_q, γ_k ∈ R^8` are shared by the 4 heads and belong to the block. RoPE: with `θ_j = 10000^{−2j/8}` for j = 0..3, angles `φ_{t,j} = t·θ_j` (t = 0..T−1), duplicated to 8 dimensions as [φ, φ], `RoPE(x) = x ⊙ cos φ + [−x_{4:8}, x_{0:4}] ⊙ sin φ`.
4. `o = softmax(q kᵀ / sqrt(8) + M) v`, where M is the causal mask (0 for j ≤ i, −∞ for j > i), shape (B, 4, T, 8).
5. Head gate (G1 position, head-wise): `γ = sigmoid(a W_g)`, `W_g ∈ R^{32×4}`, shape (B, T, 4). Then `o_{b,h,t,:} ← o_{b,h,t,:} · γ_{b,t,h}`, and the heads are concatenated back to (B, T, 32).
6. `x ← x + RMSNorm_{g^k_ao}(o W_o)`, `W_o ∈ R^{32×32}`.
7. `c = Canon_C(RMSNorm_{g^k_mi}(x))`, Canon_C has m = 32.
8. `[p, s] = c W_in`, `W_in ∈ R^{32×160}`, with p and s of shape (B, T, 80) each. `x ← x + RMSNorm_{g^k_mo}((SiLU(p) ⊙ s) W_out)`, `W_out ∈ R^{80×32}`.

**Output.** `z = RMSNorm_{g_f}(x_10) Eᵀ`, shape (B, T, 512). `logits = 30 · tanh(z / 30)`. The model returns `logits`. The training loss is the fixed protocol cross-entropy on them.

**Initialization**

| parameter | init |
|---|---|
| E (token embedding, tied) | N(0, 1/d), std 0.177. Own reasoning: after the input RMSNorm the scale of E only sets the initial output logits, and std 1/sqrt(d) gives logits with std ≈ 1 against a unit-gain final norm |
| W_qkv, W_g, W_o, W_in, W_out | PyTorch nn.Linear default: U(−1/sqrt(fan_in), 1/sqrt(fan_in)) |
| Canon weights w (A, B, C) | U(−0.5, 0.5). This is the nn.Conv1d default for fan_in = kernel = 4, which the official Canon code keeps (`module.reset_parameters()`, "Use Kaiming initialization") |
| all RMSNorm gains (g_emb, g^k_*, γ_q, γ_k, g_f) | 1 |

**Weight-decay exemption.** All RMSNorm gains (1,408 parameters: g_emb, the 40 per-application gains, γ_q, γ_k of each block, and g_f) get weight decay 0. Every other parameter, including E, the Canon weights and the gate, gets weight decay 0.01. Source: nanoGPT `configure_optimizers` (Karpathy, https://github.com/karpathy/nanoGPT/blob/master/model.py) exempts "all biases and layernorms" (all tensors with dim < 2). `model.no_weight_decay_param_names()` returns the exempt names; each name ends in `.gain`. The design stays stable if the harness ignores the exemption, because decay 0.01 then only pulls the gains toward 0 slowly (λ·lr = 1e-4 per step), against gradients that AdamW turns into updates of up to about lr per step. This is my reasoning, not a measurement.

## Parameter count

| component | count | tensors |
|---|---:|---|
| token embedding (tied) | 16,384 | 512 × 32 |
| embedding RMSNorm gain | 32 | |
| per unique block: W_qkv | 3,072 | 32 × 96 |
| per unique block: Canon A / B / C | 128 + 384 + 128 = 640 | 32×4, 96×4, 32×4 |
| per unique block: γ_q, γ_k | 16 | 8 + 8 |
| per unique block: head gate W_g | 128 | 32 × 4 |
| per unique block: W_o | 1,024 | 32 × 32 |
| per unique block: SwiGLU W_in, W_out | 5,120 + 2,560 = 7,680 | 32×160, 80×32 |
| per unique block, total | 12,560 | |
| 4 unique blocks | 50,240 | |
| per-application Peri-LN gains | 10 × 4 × 32 = 1,280 | |
| final RMSNorm gain | 32 | |
| **total** | **67,968** | |

`python model.py` prints `trainable parameters: 67968`, which is −0.70 % against 68,448 and inside [65,026, 71,870]. The tied embedding is counted once. Of the total, 1,408 are RMSNorm gains (weight-decay exempt).

## Numerical stability

The forward pass has no exponential or multiplicative recurrence across depth. Each sublayer adds a vector whose RMS a norm fixes. Each step that can grow is bounded as follows.

1. **Embedding input.** `x_0 = RMSNorm(E[ids])` has RMS equal to |g_emb| no matter how large or small E becomes.
2. **RMSNorm division.** The divisor is `sqrt(mean(x²) + 1e-6) ≥ 1e-3`, so the factor is at most 1000 and a zero vector gives 0, not NaN. Each RMSNorm input is a residual stream that already holds x_0 (RMS ≈ |g_emb|), or a projection of such a stream, so it does not approach zero unless gains collapse. Gradient clipping at 1.0 and AdamW's normalized update bound the step even then.
3. **Residual stream growth (Peri-LN).** Each of the 20 sublayers adds `RMSNorm_g(F(·))`, whose RMS is at most max|g|, whatever happens inside F. So `RMS(x_L) ≤ |g_emb| + Σ_{20 sublayers} max|g^k|`, which is linear in depth with no compounding. Peri-LN (Kim et al. 2025) and Gemma 2 use this placement for training stability. MoEUT (Csordás et al. 2024) shows that pre-LN residual growth is a specific problem for shared layers, because a shared layer cannot set a different output scale at each depth. Here each loop step owns its output gain g^k_ao and g^k_mo, so each loop step can set its own scale.
4. **Looping.** The shared group runs 4 times additively. Its weights do not multiply the state repeatedly, so loops add bounded terms (item 3) and cannot raise a quantity to the 4th power. Shared weights receive the sum of 4 gradients, but AdamW normalizes each update to about lr per element and clipping caps the global norm at 1.0. No truncated backpropagation is used, and gradients flow through all applications along the identity residual path.
5. **Attention logits (no blow-up from the missing scale).** Queries and keys are RMS-normalized per head after the Canon-B convolution and before RoPE. RoPE is a rotation and keeps norms. So `|q·k|/sqrt(8) ≤ sqrt(8) · max|γ_q| · max|γ_k|`, which is 2.83 at init. This is qk-layernorm, the fix for attention-logit growth in small models at high learning rates (Wortsman et al. 2023). I deviate from the official Canon code, which applies QK-norm before Canon-B: a residual convolution after the norm would remove this bound. The logit can still grow through γ_q and γ_k, but only by additive AdamW steps (≤ about lr each), not by multiplying weight norms across layers. The softmax kernel subtracts the row maximum, so exp cannot overflow.
6. **Attention output.** Softmax weights are convex, so `|o| ≤ max|v|`. The sigmoid gate is in (0, 1). After W_o the output norm resets the scale (item 3).
7. **Canon convolutions.** These are linear: `|Canon(u)| ≤ (1 + Σ_i |w_i|) · max|u|`, and the input is RMS-normalized (A, C) or a linear map of a normalized vector (B). Any growth stays inside the sublayer, because the output norm or the QK-norm follows it.
8. **SwiGLU product.** The product of two linear maps of a normalized input is quadratic in the weights. fp32 overflow needs values near 3e38, which would need weight entries of order 1e9. AdamW with lr ≤ 1e-2 for 30,114 steps moves an entry by at most a few hundred in the worst case. The output norm removes its scale before the residual add.
9. **Output logits.** `logits = 30 tanh(z/30)`, so |logit| ≤ 30 by construction (Gemma 2 uses cap 30 for final logits). log Z then stays in [−30, 30 + ln 512], and the logit gradient of the cross-entropy is in [−1, 1] times a tanh derivative ≤ 1. This replaces z-loss, which the fixed loss forbids, against the output-logit divergence that Wortsman et al. (2023) report.
10. **Positions.** RoPE tables are computed in float64 and stored in fp32, so angles up to 127 rad lose no precision in the table.
11. **Divisions.** The only divisions are RMSNorm (item 2), the constant 1/sqrt(8), and the constant 1/30.

Measured on the CPU with random tokens, batch 16, 300 steps and peak lr 1e-2, seed 0, in a separate diagnostic run. The largest absolute activation (99.1) is in the residual stream at a block output. The largest per-token residual RMS was 22.5, which is under the item-3 bound of (1 + 20) × max|gain| = 21 × 1.53 = 32. Every normalized tensor stayed at |x| ≤ 6, and the largest gain was 1.53.

## Compute

FLOPs per token, counting a matmul as 2·m·n·k and full T×T attention (what dense SDPA kernels compute; the causal half is skipped work):

| | LCP-32 | reference |
|---|---:|---:|
| linear layers, forward | 10 × 23,808 + head 32,768 = 270,848 | 18 × 6,144 + head 16,384 = 126,976 |
| attention QKᵀ + AV, forward (T = 128) | 10 × 2·2·128·32 = 163,840 | 18 × 2·2·128·16 = 147,456 |
| Canon convolutions, forward | 10 × 1,280 = 12,800 | 0 |
| **forward** | **≈ 447,000** | **≈ 274,000** |
| **forward + backward (×3)** | **≈ 1.34 M** | **≈ 0.82 M** |

The matmul part was checked with `torch.utils.flop_counter.FlopCounterMode` on CPU: 812,544 (LCP-32) and 380,928 (reference) forward+backward FLOPs per token. These equal 3 × the linear rows above exactly. The CPU counter did not count SDPA, so the attention row is analytic. LCP-32 needs about 1.6× the reference FLOPs: 110 GFLOP per step of 81,920 tokens, against 67 GFLOP.

Memory (eager PyTorch, CPU, batch 16 scaled to 640): tensors saved for backward are 4.57 GB for LCP-32 and 1.79 GB for a reference reimplementation. With the 168 MB logits and their gradient, I estimate the peak at about 5–5.5 GB, under the 10 GB limit. torch.compile usually saves fewer tensors (it recomputes cheap pointwise ops). If SDPA in fp32 on a T4 falls back to the math kernel, the 10 attention-probability tensors add at most 10 × 168 MB = 1.7 GB, and the peak stays under 10 GB.

Step time on one T4 (estimate, not measured: no GPU was allowed): at d = 32 every kernel is small, so the step is limited by memory bandwidth, not FLOPs. Peak fp32 is 8.1 TFLOPS, so 110 GFLOP is about 14 ms at peak and about 30 ms at a realistic 25–50 %. Memory traffic is about 3× the saved bytes (write in forward, read in backward, write gradients): about 14 GB per step, or about 55 ms at about 250 GB/s effective bandwidth. With a 2–4× allowance for kernel inefficiency and launch overhead under torch.compile, I estimate 0.15–0.35 s per step, under the 0.6 s limit. Relative check: the eager CPU step at batch 16 was 53 ms against 25 ms for the reference (2.1×), so LCP-32 fits if the reference runs at ≤ 0.28 s per step. torch.compile on CPU compiled the model without errors, and the compiled loss and gradients matched eager within 5e-7 and 1e-7.

## Evidence

| decision | source | what I used |
|---|---|---|
| Width 32 instead of 16; tied embeddings | Godey, de la Clergerie, Sagot, "Why do small language models underperform? Studying LM Saturation via the Softmax Bottleneck", 2024, https://arxiv.org/abs/2404.07647 | Small hidden sizes limit the linear output head (softmax bottleneck) and degrade small LMs. The reference head has rank 16 over 512 tokens. Width 32 doubles that rank. I read the abstract only. |
| Weight sharing for depth; tied embeddings | Liu et al., "MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases", 2024, https://arxiv.org/abs/2402.14905 | Embedding sharing and block-wise weight sharing at no parameter cost gave +0.7 / +0.8 accuracy points at 125M / 350M. |
| Middle loop (prelude, looped group, coda) at fixed parameters | Prairie et al., "Parcae" (looped LMs), 2026, https://arxiv.org/abs/2604.12946 | Looping the middle third at equal parameters lowered validation perplexity at 140M (21.48 → 19.06) up to 1.3B (11.95 → 11.42); the gain is largest at the smallest size. I did not use its decay-injection or depth sampling (see Risks). |
| Loop count r = 4, value of a recurrence | Schwethelm et al., "How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models", 2026, https://arxiv.org/abs/2604.21106 | A block run r times is worth r^0.46 unique blocks (φ = 0.46, CI 0.41–0.53). So r = 4 gives ≈ 1.9× the shared block's capacity. Truncated BPTT lowered φ, so I backpropagate through all loops. |
| Group of 2 shared blocks; layer-norm scheme for shared layers | Csordás et al., "MoEUT: Mixture-of-Experts Universal Transformers", 2024, https://arxiv.org/abs/2405.16039 | G = 2 non-shared layers per repeated group was optimal at 244M. Pre-LN residual growth is a problem for shared layers. I used Peri-LN with per-loop gains instead of their MoE and peri-layernorm. |
| Per-loop-step parameters (own norm gains per application) | Bae et al., "Relaxed Recursive Transformers", 2024, https://arxiv.org/abs/2410.20672 | Depth-specific small parameters (they use LoRA) relax strict tying. Using per-application RMSNorm gains (128 parameters per application) as that relaxation is my own choice. |
| Canon layers A, B, C (kernel 4, residual, no activation, no bias, default init) | Allen-Zhu, "Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers", 2025, https://arxiv.org/abs/2512.17351, and official code https://github.com/facebookresearch/PhysicsLM4 (`huggingface/canon_helper.py`, `modeling_llama_canon.py`) | Definition `h' = h + conv1d([h_t..h_{t−3}])`, placements A (after the attention norm), B (on QKV), C (after the MLP norm). "Canon-ABC … perform strongly." An activation brings no benefit. Default Conv1d init. Canon-D is omitted to save 2,560 parameters. |
| Head-wise sigmoid gate after SDPA (G1) | Qiu et al., "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free", NeurIPS 2025, https://arxiv.org/abs/2505.06708 | `Y' = Y ⊙ σ(X W)`, X = normalized block input. Head-wise G1 gets most of the elementwise gain (PPL 6.026 → 5.792 vs 5.761) at about 1 % of its parameters. It improves stability at high learning rate (the baseline diverged at 8e-3). |
| QK-norm | Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities", 2023, https://arxiv.org/abs/2309.14322 | Attention-logit growth appears in small models at high learning rate. qk-layernorm removes it. Output-logit divergence exists (I bound it with the soft-cap, because the loss is fixed). |
| Peri-LN (RMSNorm on input and output of each sublayer, output gain init 1, optional embedding norm) | Kim et al., "Peri-LN: Revisiting Layer Normalization in the Transformer Architecture", ICML 2025, https://arxiv.org/abs/2502.02732 | `y = x + Norm(F(Norm(x)))`, embedding norm, gain init 1. Lower eval loss than Pre-LN at 400M–3.2B (3.43 → 3.34 at 400M), fewer gradient spikes. |
| Final logit soft-cap 30; input+output RMSNorm | Gemma Team, "Gemma 2: Improving Open Language Models at a Practical Size", 2024, https://arxiv.org/abs/2408.00118 | `cap · tanh(logits / cap)`, cap 30 for final logits. RMSNorm on input and output of each sublayer. |
| Weight-decay exemption of norm gains | nanoGPT `configure_optimizers`, https://github.com/karpathy/nanoGPT/blob/master/model.py | "all biases and layernorms don't" decay. |
| RoPE, SwiGLU, RMSNorm, no biases | Su et al., "RoFormer", 2021, https://arxiv.org/abs/2104.09864; Shazeer, "GLU Variants Improve Transformer", 2020, https://arxiv.org/abs/2002.05202; Zhang & Sennrich, "Root Mean Square Layer Normalization", 2019, https://arxiv.org/abs/1910.07467 | Standard modern Transformer parts. RoPE also removes the reference's 2,048 position parameters. I did not re-read these three papers for this design. I mark their gains over learned positions, GELU and LayerNorm as known from prior reading, not checked here. |
| d = 32, f = 80, 4 unique blocks, r = 4, global attention everywhere, E init std 1/sqrt(d) | own reasoning | Balance of embedding cost (16,384) against block cost, the 0.6 s step limit, and the 10 GB memory limit. Not verified in a source. |

## Risks

1. **No run on real data (likelihood of a problem: medium, about 30 % that some part costs loss).** The rules allowed no GPU and no experiments on TinyStories. Every gain above comes from other scales (100M–3B models, or synthetic tasks for Canon) and none was measured at 68k parameters, 512 tokens of vocabulary, and lr 1e-2. Components can interact. For example, Peri-LN output norms rescale the sparse gated attention output.
2. **Too few unique blocks (about 20 %).** The model has 4 unique blocks against 18 unique layers in the reference. If depth from unique parameters matters more than width at this scale, the r^0.46 value of loops may not make up for it. The reference width of 16 is extreme, which lowers this risk.
3. **Shared weights at a fixed lr of 1e-2 (about 10–15 %).** A shared block's weights change the function at 4 places per step, so the effective step is larger than for an unshared layer. Peri-LN, QK-norm, the soft-cap and clipping bound the values, but optimization could still be noisier than for the reference, with a worse final loss without NaN. The smoke test shows finite training on random tokens only.
4. **Step time over 0.6 s on a T4 (about 10–15 %).** This is an estimate, not a measurement. The design needs about 1.6× the reference FLOPs and about 2.1× its eager CPU time. If it is too slow, LOOP_COUNT = 3 removes 2 applications, about 20 % of the time and 256 gain parameters (the total stays in budget at 67,712). That would change the design and would need a new decision.
5. **Output rank 32 is still a bottleneck (about 10 % that it decides the result).** A rank-32 head over 512 tokens still limits the output distribution (Godey et al.). I did not add a mixture of softmaxes, because its benefit at this scale is unverified and it doubles the head cost.
6. **Harness ignores the weight-decay exemption (low impact, about 5 %).** The norm gains are then decayed at 0.01. That is a small pull, and stability does not depend on it.
7. **Canon at tiny width (low, about 5 % that it hurts).** The evidence is from 1B-scale and synthetic tasks. It costs 2,560 parameters (3.8 %). The residual form makes the identity map the starting point, so it should not cost much if it does not help.

## Smoke test results

`smoke_test.py` ran on the CPU (torch 2.13.0), and its output is in `smoke_test.log`.

- (a) Budget: PASS. 67,968 parameters (−0.70 %), inside [65,026, 71,870].
- (b) Causality: PASS. The test changed the token at positions 0, 1, 5, 63, 64, 126 and 127. The logits before each position were bit-identical (max |diff| = 0). The logits at and after the position changed (max |diff| 2.4–6.1).
- (c) 300 AdamW steps per seed (lr 1e-2, 30-step warmup, cosine to 0, clip 1.0, wd 0.01 with the norm-gain exemption), batch 16 × 128 random tokens: PASS for seeds 0, 1 and 2. There was no NaN or Inf in the loss, the gradients, the parameters or any module output. The loss went from 6.72–6.74 to 6.238–6.241, which is the uniform-token floor ln 512 = 6.238 for random tokens. The largest absolute activation was 99.1 / 82.4 / 60.3 (seed 0 / 1 / 2). The largest pre-clip gradient norm was 1.36 / 1.40 / 1.49. At step 1 it was 1.28–1.39, and all logged values from step 25 on were 0.07–0.17, so the maximum falls in the first 25 steps of warmup.
