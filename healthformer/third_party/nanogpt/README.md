# nanoGPT-derived code map

This directory records the provenance of source incorporated into the
HealthFormer recipe. It does not contain a separate copy of nanoGPT source.

## Source revisions

- **nanoGPT:** <https://github.com/karpathy/nanoGPT>, revision
  [`f08abb45bd2285627d17da16daea14dda7e7253e`](https://github.com/karpathy/nanoGPT/commit/f08abb45bd2285627d17da16daea14dda7e7253e),
  particularly `model.py`. This is the upstream revision used to identify the
  GPT model scaffold represented here.
- **build-nanogpt source lineage:** <https://github.com/karpathy/build-nanogpt>,
  revision
  [`6104ab1b53920f6e2159749676073ff7d815c1fa`](https://github.com/karpathy/build-nanogpt/commit/6104ab1b53920f6e2159749676073ff7d815c1fa),
  particularly `train_gpt2.py`. This file is the closest structural/textual
  match for several later nanoGPT tutorial patterns used by HealthFormer,
  including `NANOGPT_SCALE_INIT`, fused AdamW selection, and the cosine
  learning-rate schedule.

## Portions adapted into this repository

The following inventory is intentionally conservative: it treats a complete
local unit as adapted even where HealthFormer has substantially modified it.
Line numbers can move, so symbols are the stable identifiers.

| Local file | Local portions | Upstream concepts/source portions |
| --- | --- | --- |
| `model.py` | `CausalSelfAttention` | Combined QKV projection, head reshaping, scaled dot-product causal attention, output projection, and residual-projection scaling pattern. |
| `model.py` | `MLP` | GPT feed-forward scaffold using `Linear`, approximate GELU, projection, and residual scaling. |
| `model.py` | `Block` | Pre-normalized attention/MLP residual block scaffold. |
| `model.py` | `GPT.__init__`, `GPT._init_weights`, and the transformer-stack portion of `GPT.forward` | `ModuleDict`/`ModuleList` GPT backbone, final layer normalization, language-model head, and GPT-style initialization. |
| `model.py` | `MultiModalTransformer.configure_optimizers` | Parameter grouping by tensor dimensionality and optional fused AdamW selection. |
| `model.py` | `top_k_logits` and `sample_from_logits` | Top-k filtering and multinomial sampling pattern used by GPT generation. |
| `trainer_training.py` | `TrainerTrainingMixin.get_lr` | Linear warmup followed by cosine decay to a minimum learning rate. |

## HealthFormer modifications

The adapted transformer scaffold is not an unmodified nanoGPT model.
HealthFormer adds or changes, among other things:

- modality, temporal, demographic, continuous-value, and external text
  embeddings;
- explicit attention masks, Q/K RMS normalization, value extras, sparse
  attention gates, configurable dropout, and zero-initialization behavior;
- a multimodal vocabulary and loss implementation, including continuous-value
  objectives and modality-specific reporting;
- alternate optimizers and HealthFormer configuration/logging integration;
- schedule edge-case handling and a substantially different training loop.

## Retained notice

The complete nanoGPT MIT copyright and permission notice is retained verbatim
at [`third_party/nanogpt/LICENSE`](LICENSE). Source-level headers in `model.py`
and `trainer_training.py` point to this provenance record and to the repository
root `THIRD_PARTY_NOTICES.md`.

The `build-nanogpt` repository did not contain a standalone license file at the
revision listed above, but its README declares `MIT` under its License
heading.
