# How each method follows its source

How each arm of train.py follows its paper and official code, and what it changes or leaves out.

### Protocol and shared code (train.py)
- ouroboros_periln_x8, loom_periln_x8 and hypernet_periln_x8 each add one method to periln_x8.
- Weight decay: the base GPT-Neo parameters decay in every arm. The new parameters of a loop method follow its
  official code (or its paper, where no code exists); exempt_from_weight_decay marks them, and make_optimizers puts them
  in an AdamW group with weight_decay 0.
- residual_scale and peri_ln change the residual branches of the looped layers (LoopedBlock) of the plain loop;
  peri_ln also of the Ouroboros, LOOM and hypernetwork loops.

### ReinjectedLoop (reinject_x8)
- Source: Marchenko et al. 2026, arXiv:2610.00673, Sec. 4.1, Eq. 1. Pass t > 1 starts from w e + (1 - w) h_{t-1}:
  h_{t-1} is the output of the previous pass, e the input of the first pass, w = sigmoid(a) one learned scalar shared
  by all passes.
- The paper loops the whole decoder, so its e is the token embedding; here the loop starts after layer 1, so e is the
  output of layer 1.
- Init: a = 4.6 gives w = 0.99 (App. F.2). It is the paper's value for a pretrained model that it converts into a
  looped model (Sec. 4.1, App. F.2), not for a model trained from the start.
- Weight decay: only a is exempt ("Weight decay is 0.1 for attention and MLP projections and for LoRA parameters, and
  zero otherwise", App. F.4).
- Left out: the shared exit gate and the exit-weighted, smoothed loss over all passes (Eq. 2, Table 16), because the
  protocol trains on the output of the last pass only.

### HyperLoop (hyperloop_x8)
- Source: Zeitoun, Torroba-Hennigen, Kim 2026, arXiv:2604.21254, Sec. 3; no public code. The loop input is copied
  into n = 4 streams y (the paper's setting, Sec. 4); each pass l has its own hyper-connection (the paper's
  loop-specific HCs; train.py stacks the rows pre, post, res of each pass in one parameter):

      z = RMSNorm(flatten(y))
      H_pre = sigmoid(a_pre (W_pre z) + b_pre),  H_post = 2 sigmoid(a_post (W_post z) + b_post)
      H_res = diag(sigmoid(a_res (W_res z) + b_res))
      y <- H_res y + H_post (F(H_pre y) + e_l)

  with F the middle layers (their own skip connections kept) and e_l a learned loop position embedding; the streams
  are averaged after the last pass. The RMSNorm eps is F.rms_norm's default for fp32, the training dtype.
- Init: the paper reports two schemes: PyTorch defaults for every weight (main results), and in App. C N(0, 0.02) for
  every weight except the layers that write to the residual stream, which get N(0, 0.02 / sqrt(2 * unrolled depth)).
  W and e_l use the N(0, 0.02) of App. C; the shared GPT-Neo base keeps the unscaled N(0, 0.02) of Hugging Face for
  every weight. a (alpha_pre, alpha_post, alpha_res) starts at 0.01 as in mHC (Xie et al. 2025, arXiv:2512.24880,
  Table 5). The biases start at 0, because neither paper states their init.
- Weight decay: the paper states 0.1 with no exemption (App. A) and has no public code, so no parameter is exempt.

### ParcaeLoop (parcae_x8)
- Source: Prairie, Novack, Berg-Kirkpatrick, Fu 2026, arXiv:2604.12946, as the official code computes it
  (github.com/sandyresearch/parcae, DiagonalInjection and core_block_forward). With e = LN(loop input), each pass is

      x <- exp(-dt A) x + dt B e,   x <- F(x)

  with A = exp(log_A) > 0 and dt = softplus(dt_bias) per channel, so the keep factor exp(-dt A) is in (0, 1), and F
  the middle layers (their own skip connections kept). The state starts as small noise, and C maps the last state to
  the input of the next layer.
- Init as the code: log_A = 0; dt for a keep factor exp(-dt A) of sqrt(1/5) in every channel
  (parcae_lm/models/parcae/init.py); B = I. C is an orthogonal matrix times std * sqrt(width), the code's rule
  (parcae_lm/utils/init.py, wrapped_trunc_ortho; init_orthogonal=True in every released config) with this model's
  init std; the code's trunc_orthogonal_ takes Q of a truncated normal and torch's orthogonal_ Q of a normal, and
  both give every singular value equal to the gain. The paper's text says N(0, 2/(5d)) instead; this arm follows the
  code.
- Start state: the code's "like-init", truncated N(0, std) noise cut at 3 std, with std this model's (embedding) init
  std. It is drawn as torch.nn.init.trunc_normal_ draws it (erfinv of a uniform in (-erf(3/sqrt 2), erf(3/sqrt 2))),
  inline, because trunc_normal_'s .item() calls break the compiled graph.
- Weight decay: the code exempts log_A, dt_bias, B and C (_no_weight_decay). Its launch path (MuonAdamW:
  recpre/optim/muon_adamw.py:107,121 and recpre/optim/__init__.py:24) puts the norms and these parameters in an AdamW
  group whose weight decay is 0.0 in every launch config (paper Tables 20-21), so the input norm is exempt too.
- Left out: the per-sequence loop-count sampling and the truncated backpropagation, which are training-protocol
  changes.

### MeSHLoop (mesh_x8)
- Source: Yu et al. 2026, arXiv:2510.07739, Sec. 3.2 and App. C; official code github.com/LivingFutureLab/MeSH,
  modeling_gpt_neox.py. The module runs the first layer and the passes through the middle layers. The buffer has
  B = passes + 3 slots per token (the paper's B = N_loop + 3, App. E.2), m_0 = the embeddings e and the others 0.
  Each step s (the first layer, then each pass) has input x_s, output y_s of its layers, and its own routers:

      w_s = softmax(W_write^s x_s + b_write^s),   r_s = softmax(W_read^s x_s + b_read^s)   (over the B slots)
      m_b <- m_b + w_s,b y_s,   x_{s+1} = sum_b r_s,b m_b

  and the last x goes to the last layer.
- The first step's routers read e, as the code does (the paper's Algorithm 2 feeds them the first layer's output).
- Init: the routers use this model's N(0, 0.02) init with zero biases, as the code uses its own init scheme for them.
- Weight decay: the code trains with the Hugging Face Trainer, whose default optimizer exempts biases from weight
  decay, so the router biases are exempt.
- Memory: the buffer is not stored. m_b = [b = 0] e + sum_i w_i,b y_i, so sum_b r_b m_b = r_0 e + sum_i <r, w_i> y_i,
  a sum over the kept outputs with per-token weights, without B copies of the hidden states.

### GRTLoop (grt_x8)
- Source: Hegazy, Alanwar, Elhoushi 2026, arXiv:2608.15062, Sec. 3, as the official code computes it
  (github.com/Amr-Hegazy1/gated-recurrent-transformer, model.py). With h_pre the loop input and h_0 = h_pre, each
  pass is (Eqs. 2-5)

      o = F(W_proj [h + eps_x; h_pre]),   g = sigmoid(f_g(LN_2C([LN_x(h); LN_h(h_pre)])) / tau + eps_g),
      h <- g h + (1 - g) o

  with F the middle layers, f_g = Linear(2C -> C, no bias) -> SiLU -> Linear(C -> C) with its bias at +4
  (g = sigmoid(4) = 0.98 at the start; model.py, gate_init_bias), and tau = 1.
- As in the code (bias = False), W_proj and the first gate layer have no bias and the three LayerNorms have a gain and
  no bias; Linear weights start at N(0, 0.02).
- Weight decay: the code exempts every 1-D parameter (the gains and the gate bias).
- Noise: eps_x ~ N(0, 0.1^2 I) and eps_g ~ N(0, 0.1^2); sigma_x = sigma_g = 0.1 in all GRT runs (Sec. 4; official
  code config/_common.py, noise_std). Both are part of the method and are drawn again on every pass. As in the code
  (model.py, forward), eps_x goes only into the input of W_proj, so the gate and the carried h stay clean, and eps_g is
  one value per token for all channels (randn_like(gate_features[..., :1])); the paper's text says "per-scalar".
- The noise is drawn only in training mode: the paper injects eps_g "during training" (Sec. 3.3), runs its
  diagnostics "with inference noise disabled" (App. E), and the code's config says both noises are "Applied during
  training only" (model.py, GPTConfig.noise_std), although its forward does not test self.training. The official
  validation loss keeps the noise (train.py, estimate_loss: model.eval(), then model(X, Y, ...)); this arm evaluates
  without noise.
- W_proj [h; h_pre] = W_h h + W_pre h_pre: the h_pre half is the same on every pass, so it is computed once.
- Left out: the random loop count r ~ U{1, ..., R} (Sec. 3.4), because it changes the training protocol, which fixes
  the passes of each arm.

### LoopedBlock: residual scaling (scaled_x8) and Peri-LN (periln_x8)
- A GPT-Neo block of the looped middle pair with changed residual branches, h <- h + s N_out(f(LN(h))) for the
  attention branch f, then for the MLP branch f, where f ends with its output projection and that projection's bias,
  and LN is the block's own ln_1 or ln_2. The first and the last layer run once and stay stock GPT-Neo blocks. The two
  methods are separate arms.
- Residual scaling (scaled_x8): s = 1/N with N the passes, N_out the identity. Source: Wang et al. 2026,
  arXiv:2606.18524v3 ("Loop-µP: Residual Scaling and Hyperparameter Transfer in Looped Transformers"; v2 is "On the
  Residual Scaling of Looped Transformers: Stability and Transferability"), official code github.com/Outsider565/LoopMuP
  (commit 4b896fa). Table 1 and App. E.2, Table 3: "X + a N^-1 m_L^-1/2 MHA(LN(X))" and "Z + a N^-1 m_L^-1/2
  MLP(LN(Z))", with a = 1 (Table 4); the code multiplies both branch outputs by a / N * m_L^-alpha_L
  (experiments/nanogpt/model.py:64-67 and 159-162; src/loopmup/__init__.py:83-92 and 122-123, a hook on o_proj and
  down_proj, so a projection bias is inside the branch). The factor is fixed, not learned; there is no new parameter
  and no init change. m_L = distinct layers / distinct layers of the base model (src/loopmup/__init__.py:53-57), and
  the base model is this 4-layer model at N = 1, so m_L = 1 and s = 1/N: "a model tuned at N = 1 can be looped by
  rescaling only its residual branches" (Sec. 3.3).
  - Left out: the paper loops the whole stack ("We keep the token embedding and unembedding head outside the loop and
    repeat a stack of L distinct layers for N loops", Sec. 4); here only the middle pair loops, so the first and the
    last layer have N = 1 and s = 1.
  - Optimizer: the rules of Table 1 do not depend on N ("Apart from the branch multiplier, the two columns share the
    same initialization, learning-rate, weight-decay, and AdamW ϵopt rules", Sec. 3.3), so the arm keeps the
    protocol's optimizer. The code's base recipe trains norm gains and biases without weight decay
    (src/loopmup/__init__.py:153-164), but the protocol decays every GPT-Neo parameter in every arm.
- Peri-LN (periln_x8): s = 1, N_out a LayerNorm over the hidden size with a learned gain and bias, eps 1e-5, gain 1
  and bias 0 at init. Source: Kim et al. 2025, arXiv:2502.02732v3, Sec. 3.3, Eq. 3: "y_l = x_l +
  Norm(Module(Norm(x_l)))", Module the attention or the MLP; no official code is public.
  - Norm type: the paper "primarily employ[s] RMSNorm" (Sec. 4.1), but "LN refers to both LayerNorm ... and RMSNorm"
    (footnote 2) and "we did not observe any notable performance differences in our RMSNorm and LayerNorm replacement
    experiments" (App. G.4). Eq. 3 uses one Norm at both places and GPT-Neo's ln_1 and ln_2 are LayerNorms with a
    bias, so N_out is the same kind.
  - Gain: learned, starts at 1 ("we set γ to its initial value of 1"; "allowing γ to be learnable yields slightly
    better performance", Sec. 5.3).
  - eps: the paper gives none; 1e-5 is GPT-Neo's layer_norm_epsilon and Megatron-LM's default layernorm_epsilon
    (core_r0.10.0, megatron/core/transformer/transformer_config.py:64). At this width the branch variance at init
    (about 1e-6 to 5e-5) is close to eps, so N_out normalizes only partly until the branches grow.
  - Weight decay: the paper trains with Megatron-LM (Sec. 4.1) and states no exemption; Megatron-LM's default groups
    exempt biases and 1-D parameters ("Do not regularize biases and norm parameters", core_r0.10.0,
    megatron/core/optimizer/__init__.py:92-94; pretrain() passes no condition, megatron/training/training.py:323 and
    649-651), so the gain and the bias of N_out train without weight decay.
  - Left out: the paper "applies LN twice within each layer ... and further normalizes the input and final output
    embeddings" (Sec. 3.3). Here only the looped pair gets N_out; the first and the last layer stay Pre-LN, and the
    "(Optional) Initial Embedding Normalization" is not used. The final normalization is GPT-Neo's ln_f, which every
    arm has.

### OuroborosLoop and FusedOuroborosLoop (ouroboros_periln_x8)
- Source: Jaber and Jaber 2026, arXiv:2604.02051, Sec. 3, Algorithm 1, as the official code computes a step
  (github.com/RightNow-AI/ouroboros, commit f2326cc, ouroboros/ouroboros_v2.py, _run_recurrent_step, lines 441-461;
  line numbers below are of that file unless named). With h the loop input, pass t = 0 .. N-1 is

      h_bar = the mean of h over the positions <= the token's position
      delta_lk = W_lk SiLU(W_2 SiLU(W_1 [SiLU(P h_bar + p); e_t] + b_1) + b_2)
      h_new = F(h) with each target weight W of layer l changed to W + (alpha / r) B_lk diag(delta_lk) A_lk
      h_new = h_new / RMS(h_new) * gamma_t
      g = sigmoid(W_g [h_new; h] + b_g),   h <- g h_new + (1 - g) h

  with F the looped pair (each layer keeps its own skip connections and Peri-LN output norms) and k the targets q, k,
  v, out_proj, c_fc and c_proj (GPT-Neo's names for the paper's Q, K, V, O, up, down; GPT-Neo's MLP has no gate
  projection). The gate replaces the plain loop's h <- F(h).
- OuroborosBlock computes each changed projection as x (W + c B diag(delta) A)^T + b = x W^T + b + c ((x A^T) * delta)
  B^T, c = scaling, so no per-token weight is built; A (r x in) is lora_down and B (out x r) lora_up.
- The step norm and the gate wrap each pass of the pair, as the code wraps each pass of its one-layer recurrent block;
  one controller call per pass gives delta for every target of both layers, as the code's one call per step gives it
  for every target of its block (the heads of each layer are applied as one matmul just before that layer, the same
  math).
- As in the code: StyleNet ends with a SiLU (lines 114-119; the paper writes only 3s -> 2s -> s); the heads W_lk have
  no bias and start at 0 (lines 122-129); the gate is Linear(2d -> d) with weight 0 and bias -2 on [h_new; h_old]
  (lines 41-48), so sigmoid(-2) = 0.12 and the gate keeps 88% of h at init (paper Sec. 3.4); gamma_t starts at 1,
  eps 1e-6 (PerStepLayerNorm default, lines 55-64); the other linears keep PyTorch's default init and e_t PyTorch's
  N(0, 1); e_t and gamma_t have one row per step up to the largest depth (max_recurrence, lines 360-369), here the fixed
  number of passes.
- Changes that this model needs:
  - Causal h_bar: the code pools over the whole sequence (hidden_states.mean(dim=1), line 142), so the delta of a token
    would read later tokens, and a causal LM could read its own targets. Here h_bar is the running mean over the
    positions up to each token, so delta is per token.
  - From scratch: the code has no path without a pretrained model. Its bases start at 0 (lines 177-178) and get values
    only from the SVD of the removed layers (lines 349-355), so without them dW stays 0. Here A and B are trainable,
    one pair per target per looped layer, shared by all passes as the paper's bases are; only delta changes per pass.
    A starts with orthonormal rows (torch's orthogonal init, gain 1), as the code's A = V_r^T, the top right singular
    vectors (lines 189-190; paper Eq. 1). B starts at N(0, 0.02), this model's init std, not at the code's
    U_r Sigma_r, which needs the removed layers; with W_lk = 0 a zero B would give zero gradient to W_lk, A and B for
    ever.
  - Size: r = 4, so r / d = 1/4. The code's r = 32 (scripts/train_v2.py:26) at d = 2048 is a low-rank change; here it
    would fill all min(in, out) = 16 SVD directions (line 188), a full-rank change. The scale is the code's alpha / r
    (line 174) with alpha = 16 (scripts/train_v2.py:36), so 4. s = min(128, d) = 16: the code's s = 128 at d = 2048
    (scripts/train_v2.py:38) compresses h_bar (s <= d) and gives full-rank heads (s >= r); 16 keeps both.
  - Weight decay: the code trains all its trainable parameters in one AdamW group with weight decay
    (scripts/train_v2.py:45-48), so no new parameter is exempt; A and B are in it here, as they train.
- Left out: the code draws the depth of each batch from (4, 8, 16) (lines 483-486; scripts/train_v2.py:38), a protocol
  change; the Halter (phase 3 only) and two LayerScale modules that the code builds but never applies (lines 370-371);
  the frozen base model and bf16, because the protocol trains every parameter in fp32.
- FusedOuroborosLoop (the class the arm builds): the same math and parameters with Triton kernels
  (triton_kernels/ouroboros.py): per looped layer one kernel for LN_1 and the q, k, v projections, one for out_proj with its
  output norm, one for the MLP with its output norm; per pass one for the controller up to the heads and one for the
  step norm with the gate. delta never leaves the kernels. The looped layers must be Peri-LN layers (LoopedBlock) with
  branch scale 1, gelu_new and no dropout. tl.dot needs each dimension >= 16, so a rank below 16 runs per rank column:
  x A^T and delta are R vectors per token, B, A and H act through outer products, and the A, B, H gradient sums are
  kept per row of the block and summed once per program.

### HyperOuroborosLoop (ouroboros_hypernet_periln_x8)
- Method: Ouroboros (FusedOuroborosLoop, same controller, gate, step norms, rank 4, scale 4) whose bases come per
  pass from a hypernetwork: [A_t, B_t] = H e_t + b, e_t a learned pass embedding (HYPERNET_EMBEDDING_DIM = 4), as
  the generator of HyperLoRALoop. Each target projection is x W^T + b + c ((x A_t^T) * delta) B_t^T: the
  hypernetwork chooses the directions of pass t, the controller scales them per token.
- Not in either paper: Ouroboros keeps A and B fixed across passes; the hypernetwork of hypernet_periln_x8 adds a
  token-independent LoRA. This arm combines the two (no paper source).
- Init: b holds Ouroboros's initial A (orthonormal rows) and B (N(0, INIT_STD)), drawn with the same random numbers
  as ouroboros_periln_x8, and H = 0, so every pass starts with the same bases: at init the arm gives the loss and
  the gradients of ouroboros_periln_x8 bitwise. W_lk = 0 makes delta 0, so H, b and e_t get gradient 0 at init,
  as A and B do in Ouroboros.
- Weight decay: every parameter decays. b holds Ouroboros's A and B, which its code decays (scripts/train_v2.py:45-48);
  HyperFormer decays H. (hypernet_periln_x8 exempts its generator bias, which there is a LoRA bias, not the bases.)
- Parameters: 39,072 = 29,824 (ouroboros_periln_x8) + 4 x 2,304 (H) + 8 x 4 (e_t); b replaces A and B one for one.
- Kernels: the fused Ouroboros kernels take A and B as inputs, so each pass passes its own; no kernel change.

### MixtureOuroborosLoop (ouroboros_mixture_periln_x8)
- Method (no paper source): HyperOuroborosLoop with MIXTURE_EXPERTS = 8 hypernetworks,
  [A_kt, B_kt] = H_k e_t + b_k (pass embedding e_t of size 4, shared). LOOM's router (He et al. 2026,
  arXiv:2610.01153, models/moe.py; ExpertRouter, loom_route of triton_kernels/loom.py) reads the loop input (the state after the
  prelude layer) and picks each token's top 2 experts once for all 8 passes: sigmoid(x R^T) + b selects, the chosen
  sigmoid scores over their sum weight. Each target projection: x W^T + b + c sum_k w_k ((x A_kt^T) * delta) B_kt^T,
  delta from the Ouroboros controller, shared by the experts.
- Balancing: LOOM's bias update after each optimizer step (b += 2e-3 sign(mean load - load)); no extra loss.
- Init: each b_k its own Ouroboros init (orthonormal A rows, B N(0, INIT_STD)), H_k = 0, router N(0, INIT_STD),
  selection bias 0. Expert 0 takes the draws of hypernet's b, so at init the loss equals ouroboros_periln_x8 and
  ouroboros_hypernet_periln_x8 (W_lk = 0 makes delta 0); H, b, e_t, the router and the controller get gradient 0.
- Parameters: 119,840 (not matched to real_18): 29,824 + 7 x 2,304 (b_k) + 4 x 8 x 2,304 (H_k)
  + 32 (e_t) + 128 (router). Every parameter decays (Ouroboros, HyperFormer H, LOOM router).
- Kernels: sparse. The routing is fixed for all passes, so group_tokens of triton_kernels/ouroboros.py orders the tokens once per
  step by expert pair, in blocks of 16 that share one pair (fixed sizes, one compiled graph). A block reads its 2
  experts' A rows and B^T rows once and runs the rank-4 column path for each; the A and B gradient sums of a pair
  are one tl.dot per block into a (16, width) sum, added to the program's own partial when the pair changes
  (deterministic). Gradient of the router weights from the kernels.
- Compute: 150,018 MACs per token (causal attention counted), 1.736x real_18's 86,402; 17,344 steps.

### DCAMixtureLoop (mixture_dca_periln_x8)
- Source: Heddes et al. 2025, arXiv:2502.06785v2, Sec. 3, Figs. 3-4, App. H (no official code found). MixtureOuroborosLoop whose looped layers
  build their q, k and v inputs each from an own GRN-v3 read of the same entries; the q input is also the residual, and
  q, k and v have own input LayerNorms. One more read gives the loop output (the paper's y).
- Read: sum_t relu(b_t + w . LN(G_t)) G_t with w = 0 and b = 1 at init. The equation of Sec. 3.1 has the ReLU on w . G only
  (gradient 0 at w = 0 in PyTorch); Fig. 3 and App. H have it on the sum, which this arm follows. The learned gain and bias
  of the norms follow from Table 7: 80 K added parameters at 6 layers, width 512; LayerNorms with bias give 77 K, RMSNorms
  61 K.
- Entries: the paper's layer outputs whose sum is the state. Here they are the loop input, the change of each earlier
  pass (the gated state after it minus the state before it), and in the second looped layer also the first one's output.
  They sum to the running state, so the arm starts as the mixture (bitwise the same shared initial weights). Each layer
  application has its own reads (the paper's b_t, w_t are per layer). The layers outside the loop keep plain residuals.
- Weight decay: all DCA parameters decay (paper Sec. 5: weight decay 0.1, no exemption).
- Parameters: 6,464 (126,304 in total; 57,184 used per token). The shift of the key LayerNorm has gradient 0 at init
  (every key moves by the same vector).
- Compute: w . LN(G) and the weighting are counted as learned-weight products, 7,968 MACs per token:
  1.8285x real_18's training FLOPs per token, 16,469 steps.
- Kernels: grn_read of triton_kernels/dca.py loads and normalizes each entry once for all reads of a layer; ouroboros_qkv takes the
  three inputs.

### Mamba-3 and xIELU in DCAMixtureLoop (mamba3_xielu_periln_x8)
- Sources: Mamba-3, Lahoti et al. 2026, arXiv:2603.15569 (reference code: mamba_ssm 2.3.2); xIELU, Huang and Schlag, arXiv:2411.13010.
- Mamba-3 replaces the attention of all 4 layers (4 heads x 4, N = 16, one B, C group for all heads, as in the paper); no
  position embedding. In y = (L * C B^T) x, C, B and x are the query, key and value, so DCA's three reads and Ouroboros's
  q, k, v, out changes keep their targets. z, dt, A, lambda and theta read the query input and get no low-rank change.
- dt_bias and D are exempt from weight decay (mamba_ssm 2.3.2 modules/mamba3.py). The xIELU alphas decay, as there.
- Kernels: the scan keeps the state in the rotating frame, so no phase is summed; the projection of z, dt, A, lambda
  and theta is an extra output of the qkv kernel.
- Compute: 168,480 MACs per token (1.9500x real_18): the DCA arm's 157,986 minus the attention's, plus per layer
  1,344 + 256 projection and 1,280 scan MACs (state turn and decay, two rank-1 updates, readout). 15,443 steps.
- Parameters: 127,176 (DCA arm 126,304; Mamba-3 adds 728 per layer, the position embedding's 2,048 go, xIELU adds 8).

### Muon in the Mamba-3 + xIELU arm (mamba3_xielu_muon_periln_x8)
- Source: Jordan et al. 2024, kellerjordan.github.io/posts/muon; official code github.com/KellerJordan/Muon, muon.py.
  Momentum 0.95 with Nesterov, 5 quintic Newton-Schulz steps, update times sqrt(max(1, rows / columns)), lr 0.02,
  no weight decay: the code's defaults. Cosine schedule and clipping as every arm.
- Muon trains the 35 matmul weights (92,288 parameters) of mamba3_xielu_periln_x8; AdamW (lr 1e-2, weight decay 0.01, the
  project's protocol) trains the rest: the tied embedding, biases, norms, DCA reads, pass and step embeddings, alphas.
  The GRN weights of the DCA reads are one vector per read, not a map, so they stay on AdamW.
- Newton-Schulz runs per linear map of the source methods, not per fused tensor: Mamba-3's z, dt, A, lambda and theta
  projections, each W_lk head and each of the 8 hypernetworks (mark_maps): 69 maps.
- fp32 instead of the code's bf16: the project trains in fp32 and a T4 has no bf16 units. Zero padding does not change a
  Newton-Schulz result, so 61 maps run as one 32 x 64 batch and the 8 hypernetworks as a second one.
- Compute: Newton-Schulz takes 0.05% of a step's MACs. The compute match counts no optimizer (nor AdamW), so the arm
  keeps 15,443 steps.

### LCPModel (lcp32_x4)
- Source: research/lcp32/design.md, a blind design by an AI agent, made without access to this project's methods and results.
  Not a GPT-Neo model: width 32, 4 heads of 8, prelude block,
  2 shared blocks looped 4 times, coda block (10 applications); Canon-A/B/C, per-head QK RMSNorm and RoPE, head-wise
  sigmoid attention gate, SwiGLU 80, Peri-LN RMSNorm with gains per application, tied embeddings with an embedding
  RMSNorm, logits 30 tanh(z / 30). 67,968 parameters; the 50 RMSNorm gains (1,408 parameters) do not decay.
- train.py follows the specification exactly; check.py compares it with the design's reference model.py (logits, loss,
  gradients against fp64, eager and compiled, at init and off init).
- Implementation choices (same math): attention runs on triton_kernels/attention.py with q scaled by 1/sqrt(8) before the
  kernel (the kernel has GPT-Neo's no-scale form), on contiguous heads.
- Protocol: as every arm; 14,210 steps, the training compute of real_18 (causal attention counted). The loss is
  GPT-Neo's shifted next-token cross-entropy on the capped logits.

### RoutedExperts and RoutedLoop (loom_periln_x8)
- Source: He et al. 2026, arXiv:2610.01153, Sec. 3; official code github.com/hed-ucas/LOOM, commit a2ee5a7,
  models/moe.py, MoEFFN. The MoE MLP of a looped layer, with one router per pass and experts shared by all passes
  ("each layer uses a separate router for each loop, while its expert weights remain shared"), so a pass can run
  other experts than the pass before it. For pass t:

      s = sigmoid(R_t x)                                   (fp32, R_t without bias; _route, lines 645-671)
      S = the top_k largest entries of s + b                (b = expert_bias, used only to select)
      y = sum_{e in S} s_e / sum_{e in S} s_e * E_e(x) + E_shared1(x) + E_shared2(x)

  and after each optimizer step b <- b + 2e-3 sign(mean(load) - load), with load the number of tokens each routed
  expert took over all passes and processes of the step (update_expert_bias_from_load, lines 688-693;
  models/transformer.py:514-528; pretrain.py:2329-2335). R_t for t > 0 starts as a copy of R_0 (lines 611-623). The
  code routes in fp32, the training dtype here.
- Sizes: LOOM's 350M MoE (config/arch/size/T_moe_L10.yaml) has 30 routed and 2 shared experts of width d, top_k 8
  including the shared ones, bias step 2e-3. That size would add 38,240 parameters here (61,568 vs 23,328 for
  periln_x8), so a gain could come from capacity. The arm keeps the 2 shared experts and the bias step, and uses 6 routed
  experts of width 8, top 2: the 8 experts have the dense MLP's 64 hidden units, so the per-pass routers are the only
  added parameters (25,088 in total, +1,760). Each token runs 4 experts, 32 hidden units: half the dense MLP's compute.
- Each expert E_e is a GPT-Neo MLP of width LOOM_EXPERT_WIDTH (gelu_new, both biases), run sparsely by the kernels of
  triton_kernels/loom.py: each token's 2 routed and 2 shared experts only. The kernels pad the expert width to 16 with zero
  hidden units, because tl.dot needs each dimension >= 16.
- Changes that this model needs:
  - No capacity limit: the code drops the lowest-scoring slots of an expert beyond 1.5 x its mean load over the
    micro-batch (_apply_capacity, lines 229-289), so a token's output depends on later tokens of its batch, and a
    causal LM could read its own targets. Dense computation needs no expert buffer.
  - Expert type and init: the code's experts are SwiGLU with lecun-normal init (its base is a Llama); here each expert
    is the GPT-Neo MLP of this model, with this model's init: weights N(0, INIT_STD), biases 0, and R_0 N(0, INIT_STD)
    (the code: N(0, 1/sqrt(d))).
- Not used, as in the code: the paper's router z-loss (coefficient 1e-3) is never added, because lm_head.py:78-85
  reads router_z_loss_coef from a model that has no such attribute.
- Weight decay: the code trains every parameter in one AdamW group with weight decay (pretrain.py:491); expert_bias is
  a buffer.
- LOOM's other parts (residual scaling, embedding re-injection, the Looping Residual) are separate methods; Peri-LN,
  the stability method of the base arm, normalizes the expert output as LOOM's MoE output RMSNorm does.

### HyperLoRALoop (hypernet_periln_x8)
- Method: per-pass LoRA factors from a hypernetwork. Pass t has a learned embedding e_t (HYPERNET_EMBEDDING_DIM
  values), one linear map gives the factors of every target of every looped layer, and each target weight W becomes
  W + c B_t A_t for that pass:

      [A_t, B_t for each (layer, target)] = H e_t + b,   A_t: r x in,  B_t: out x r,  c = alpha / r,

  with r = HYPERNET_RANK and the targets q, k, v, out_proj, c_fc and c_proj (LOW_RANK_TARGETS). Within a pass the
  change is the same for every token; each pass gets its own subspace. c is LoRA's scale alpha / r (Hu et al. 2021,
  arXiv:2106.09685, Sec. 4.1) with the Ouroboros alpha, as in ouroboros_periln_x8.
- Sources: the generator is HyperFormer's (Karimi Mahabadi et al. 2021, arXiv:2106.04489, Sec. 2.2; official code
  github.com/rabeehk/hyperformer, commit 56b0f99, hyperformer/adapters/adapter_modeling.py:54-71,
  AdapterLayersHyperNet: one nn.Linear from an embedding to the flat weights); its embeddings start at N(0, 1)
  (adapter_utils.py, TaskEmbeddingController.set_task_embeddings), and its trainer exempts biases from weight decay
  (third_party/trainers/t5_trainer.py:121), so b is exempt. The generated factors are LoRA's B and A of each
  projection, as in TC-LoRA (Cho et al. 2025, arXiv:2510.09561, Sec. 3: W' = W + B(i, t, y) A(i, t, y), both factors
  from one hypernetwork).
- Changes that this model needs:
  - The embedding is per pass, not per task, and the generator maps it directly to the factors: HyperFormer's
    task-embedding MLP and layer-id embedding (adapter_utils.py, TaskHyperNet) would add parameters, and one embedding
    per pass already gives each pass its own factors.
  - Init: HyperFormer starts every generator at N(0, 1e-2) with bias 0 (adapter_utils.py:17-20), so both factors start
    small and nonzero. Here, as in LoRA (Hu et al. 2021, Sec. 4.1: "random Gaussian initialization for A and zero for
    B"), the rows of H and b that give B_t start at 0, so the model starts as periln_x8. The rows that give A_t start
    at N(0, 1 / (3 in E)) with bias 0, so each A_t has the variance of peft's LoRA A, U(-1/sqrt(in), 1/sqrt(in)), and
    the passes start with independent random A_t. B_t = 0 makes the gradient of e_t and of the A rows exactly 0 at
    init; it is nonzero after the first step.
