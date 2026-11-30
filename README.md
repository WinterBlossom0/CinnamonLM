# recursion_comparison

Can a small transformer that loops its middle layers match a transformer with unique layers at the same effective depth,
and which published loop methods help? 22 models on TinyStories, 3 seeds each.

![Final eval loss per arm](results_chart.png)

Interactive page: [results_chart.html](results_chart.html).

## Setup

| | |
|---|---|
| data | TinyStories (pinned revision), 512-token BPE tokenizer, context 128 |
| model | GPT-Neo, width 16, 4 heads, alternating global and local attention (window 16), tied embeddings; LCP-32 is a blind design by an AI agent (`research/lcp32/design.md`) |
| looped models | 4 unique layers, the middle pair run N times: effective depth 2 + 2N |
| training | AdamW lr 1e-2, weight decay 0.01, batch 640, cosine schedule with 500 warmup steps, grad clip 1.0, fp32, seeds 0-2 |
| compute | 3 epochs (30,114 steps); the Ouroboros arms, the arms stacked on them and LCP-32 train fewer steps, so that their training compute equals that of `real_18` (within 2%) |

`mamba3_xielu_muon_periln_x8` trains its matrix weights with Muon (lr 0.02) and the rest with AdamW.

## Results

Eval loss (nats) on the full validation split, mean ± sample std of 3 seeds. Δ is against `real_18`.

| arm | method | params | depth | steps | mean ± std | Δ |
|---|---|---|---|---|---|---|
| `mamba3_xielu_muon_periln_x8` | Ouroboros mixture + DCA + Mamba-3, xIELU + Muon | 127,176 | 18 | 15,443 | 1.9928 ± 0.0145 | −0.3274 |
| `lcp32_x4` | LCP-32, blind design by an AI agent | 67,968 | 10 | 14,210 | 2.0008 ± 0.0067 | −0.3194 |
| `mamba3_xielu_periln_x8` | Ouroboros mixture + DCA + Mamba-3, xIELU | 127,176 | 18 | 15,443 | 2.0034 ± 0.0129 | −0.3168 |
| `mixture_dca_periln_x8` | Ouroboros mixture + DCA | 126,304 | 18 | 16,469 | 2.0043 ± 0.0139 | −0.3160 |
| `ouroboros_mixture_periln_x8` | Ouroboros + mixture of hypernetworks | 119,840 | 18 | 17,344 | 2.0388 ± 0.0218 | −0.2814 |
| `real_18` | 18 unique layers | 68,448 | 18 | 30,114 | 2.3202 ± 0.0120 | baseline |
| `ouroboros_hypernet_periln_x8` | Ouroboros + hypernetwork | 39,072 | 18 | 20,076 | 2.3570 ± 0.0164 | +0.0367 |
| `real_10` | 10 unique layers | 42,592 | 10 | 30,114 | 2.4609 ± 0.0529 | +0.1407 |
| `ouroboros_periln_x8` | Ouroboros on Peri-LN | 29,824 | 18 | 20,076 | 2.4763 ± 0.0105 | +0.1561 |
| `hypernet_periln_x8` | Hypernetwork LoRA on Peri-LN | 34,880 | 18 | 30,114 | 2.6132 ± 0.0263 | +0.2930 |
| `periln_x8` | Peri-LN ×8 | 23,328 | 18 | 30,114 | 2.6630 ± 0.0190 | +0.3427 |
| `loom_periln_x8` | LOOM on Peri-LN | 25,088 | 18 | 30,114 | 2.7352 ± 0.0751 | +0.4150 |
| `scaled_x8` | Residual scaling ×8 | 23,200 | 18 | 30,114 | 2.8212 ± 0.1094 | +0.5010 |
| `recursive_x8` | Plain loop ×8 | 23,200 | 18 | 30,114 | 2.8451 ± 0.0839 | +0.5248 |
| `real_6` | 6 unique layers | 29,664 | 6 | 30,114 | 2.8593 ± 0.0020 | +0.5390 |
| `parcae_x8` | Parcae ×8 | 23,776 | 18 | 30,114 | 2.8781 ± 0.0275 | +0.5578 |
| `grt_x8` | Gated Recurrent Transformer ×8 | 24,560 | 18 | 30,114 | 2.8859 ± 0.0511 | +0.5656 |
| `mesh_x8` | MeSH ×8 | 26,566 | 18 | 30,114 | 2.9005 ± 0.0108 | +0.5802 |
| `hyperloop_x8` | Hyperloop ×8 | 30,104 | 18 | 30,114 | 2.9042 ± 0.0084 | +0.5839 |
| `reinject_x8` | Re-injection ×8 | 23,201 | 18 | 30,114 | 2.9312 ± 0.0060 | +0.6109 |
| `recursive_x2` | Plain loop ×2 | 23,200 | 6 | 30,114 | 2.9447 ± 0.0015 | +0.6245 |
| `recursive_x4` | Plain loop ×4 | 23,200 | 10 | 30,114 | 2.9560 ± 0.0077 | +0.6357 |

## Sources

- **Re-injection** — Marchenko et al. 2026, [arXiv:2610.00673](https://arxiv.org/abs/2610.00673)
- **Hyperloop** — Zeitoun et al. 2026, [arXiv:2604.21254](https://arxiv.org/abs/2604.21254)
- **Parcae** — Prairie et al. 2026, [arXiv:2604.12946](https://arxiv.org/abs/2604.12946)
- **Gated Recurrent Transformer** — Hegazy et al. 2026, [arXiv:2608.15062](https://arxiv.org/abs/2608.15062)
- **MeSH** — Yu et al. 2026, [arXiv:2510.07739](https://arxiv.org/abs/2510.07739)
- **Residual scaling** — Wang et al. 2026, [arXiv:2606.18524](https://arxiv.org/abs/2606.18524)
- **Peri-LN** — Kim et al. 2025, [arXiv:2502.02732](https://arxiv.org/abs/2502.02732)
- **LOOM** — He et al. 2026, [arXiv:2610.01153](https://arxiv.org/abs/2610.01153)
- **Hypernetwork LoRA** — Karimi Mahabadi et al. 2021, [arXiv:2106.04489](https://arxiv.org/abs/2106.04489)
- **Ouroboros** — Jaber and Jaber 2026, [arXiv:2604.02051](https://arxiv.org/abs/2604.02051)
- **DeepCrossAttention** — Heddes et al. 2025, [arXiv:2502.06785](https://arxiv.org/abs/2502.06785)
- **Mamba-3** — Lahoti et al. 2026, [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- **xIELU** — Huang and Schlag 2024, [arXiv:2411.13010](https://arxiv.org/abs/2411.13010)
- **Muon** — Jordan et al. 2024, [kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/)

How each method is adapted: `research/recursion_methods.md`.
