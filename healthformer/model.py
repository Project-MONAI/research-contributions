# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HealthFormer model components.

Portions of the transformer scaffold were adapted from nanoGPT. See
``THIRD_PARTY_NOTICES.md`` and ``third_party/nanogpt/README.md`` for the exact
source revisions, adapted portions, modifications, and retained MIT notice.
"""

from runtime import log_metrics

import inspect
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from healthformer_meds.targets import prediction_target_mask

import torch
import torch.nn as nn
import torch.nn.functional as F


original_print = print


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        if config.zero_init_mlp:
            self.c_proj.weight.data.zero_()  # Zero-initialize the residual projection.
        self.c_proj.NANOGPT_SCALE_INIT = 1
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.dropout_resid = nn.Dropout(config.dropout)

        self.head_dim = self.n_embd // self.n_head

        # (6) Extra embeddings mixed into V
        self.use_value_extras = getattr(config, "use_value_extras", False)
        if self.use_value_extras:
            print('doing use_value_extras')
            self.n_value_extras = int(getattr(config, "n_value_extras", 4))

            # Learned bank: [n_extras, n_head, head_dim]
            self.v_extra_bank = nn.Parameter(
                0.02 * torch.randn(self.n_value_extras, self.n_head, self.head_dim)
            )

            # Router produces mixture weights per token/head: [B,T,n_head,n_extras]
            self.v_extra_router = nn.Linear(self.n_embd, self.n_head * self.n_value_extras, bias=False)

            # Gate controls how much extra gets injected per token/head: [B,T,n_head]
            self.v_extra_gate = nn.Linear(self.n_embd, self.n_head, bias=True)
            nn.init.constant_(
                self.v_extra_gate.bias,
                float(getattr(config, "v_extra_gate_init_bias", -2.0))  # sigmoid(-2) ~ 0.12
            )

        # (13) Sparse attention gate (bypass attention when gate is low)
        self.use_sparse_attn_gate = getattr(config, "use_sparse_attn_gate", False)
        if self.use_sparse_attn_gate:
            print("doing use_sparse_attn_gate")
            self.sparse_attn_gate = nn.Linear(self.n_embd, self.n_head, bias=True)
            nn.init.constant_(
                self.sparse_attn_gate.bias,
                float(getattr(config, "sparse_gate_init_bias", 2.0))
                # sigmoid(2) ~ 0.88 => mostly normal attention at init
            )

        self.config = config

    def forward(self, x, mask=None, eval_=False):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # nh is "number of heads", hs is "head size", and C (number of channels) = nh * hs
        # e.g. in GPT-2 (124M), n_head=12, hs=64, so nh*hs=C=768 channels in the Transformer
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, self.head_dim)
        q = q.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        # (6) Mix extra embeddings into V
        if self.use_value_extras:
            # router weights: [B,T,n_head,n_extras]
            router_logits = self.v_extra_router(x).view(B, T, self.n_head, self.n_value_extras)
            mix_w = F.softmax(router_logits, dim=-1)

            # v_extra: [B,T,n_head,head_dim]
            v_extra = torch.einsum("bthm,mhd->bthd", mix_w, self.v_extra_bank)

            # gate: [B,T,n_head,1]
            gate = torch.sigmoid(self.v_extra_gate(x)).unsqueeze(-1)

            v = v + gate * v_extra

        if self.config.add_rms_norm:
            q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))  # QK normalization.

        # ---- SDPA attention ----
        qh = q.transpose(1, 2)  # [B, nh, T, hd]
        kh = k.transpose(1, 2)  # [B, nh, T, hd]
        vh = v.transpose(1, 2)  # [B, nh, T, hd]

        if mask is None:
            y = F.scaled_dot_product_attention(
                qh, kh, vh,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0
            )
        else:
            y = F.scaled_dot_product_attention(
                qh, kh, vh,
                dropout_p=self.dropout if self.training else 0.0,
                attn_mask=mask
            )

        # (13) Sparse attention gate: mix attention output with bypass V
        if self.use_sparse_attn_gate:
            # gate in [0,1], per token/head
            # sparse_attn_gate(x): [B, T, nh] -> transpose to [B, nh, T] -> unsqueeze to [B, nh, T, 1]
            g = torch.sigmoid(self.sparse_attn_gate(x)).transpose(1, 2).unsqueeze(-1)
            y = g * y + (1.0 - g) * vh

        # merge heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side
        # output projection
        y = self.c_proj(y)
        y = self.dropout_resid(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()

        scaling = config.dim_feedforward_scaling
        self.c_fc = nn.Linear(config.n_embd, scaling * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(scaling * config.n_embd, config.n_embd)
        if config.zero_init_mlp:
            self.c_proj.weight.data.zero_()  # Zero-initialize the residual projection.
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.dropout = nn.Dropout(config.dropout)
        self.config = config

    def forward(self, x, eval_=False):
        x = self.c_fc(x)
        if self.config.replace_gelu_with_squared_relu:
            x = F.relu(x).square()
        else:
            x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
        self.config = config

    def forward(self, x, mask=None, eval_=False):
        if self.config.add_rms_norm:
            x = F.rms_norm(x, (x.size(-1),))
        x = x + self.attn(self.ln_1(x), mask, eval_)
        if self.config.add_rms_norm:
            x = F.rms_norm(x, (x.size(-1),))
        x = x + self.mlp(self.ln_2(x), eval_)
        return x



class GPT(nn.Module):
    """
    A compact GPT-like Transformer specialized for autoregressive next-token prediction
    over a given vocabulary. It optionally integrates modality- and time-specific transformations
    and can share embedding weights with its final projection layer.

    This class is designed to be called from higher-level multi-modal wrappers (like
    :class:`MultiModalTransformer`), supplying precomputed embeddings for tokens, modalities,
    and time features. It then applies a stack of Transformer blocks (each with causal
    self-attention and feed-forward layers) followed by a final LayerNorm and a linear head
    to produce logits over `config.vocab_size`.

    **Core Features:**

    1. **Weight-Sharing**:
       - When `config.do_liors_matrix=True`, the input token embedding matrix is shared with
         the final projection layer (`lm_head`). This often saves parameters and can improve
         consistency in large language-modeling setups.

    2. **Modality and Time MLPs**:
       - If `config.complex_mod_time_emb=True`, the class defines separate MLPs to transform
         the modality- and time-embedding vectors before combining them with the token embeddings.
       - Otherwise, these MLPs default to identity mappings.

    3. **Transformer Blocks**:
       - A series of `config.n_layer` blocks (see :class:`Block`) each comprising:
         - LayerNorm
         - Multi-head causal self-attention
         - MLP with optional zero-initialization and Gelu/Squared-ReLU activation
         - Residual connections and dropout

    4. **Residual Norm Choice**:
       - If `config.add_rms_norm=True`, it applies RMS norm at various points (as a potential
         alternative to standard LayerNorm) inside each block.

    5. **Logits Saturation**:
       - By default, the logits undergo a final `tanh` scaling, i.e. `logits = 30 * tanh(logits / 30)`.
         This can help stabilize extremes in the output distribution.

    ----------
    **Initialization Arguments** (from `config`):

    - **vocab_size** (int):
      The total vocabulary size for next-token prediction.

    - **n_embd** (int):
      Dimensionality of the embeddings and hidden states.

    - **n_layer** (int):
      Number of Transformer blocks.

    - **n_head** (int):
      Number of attention heads per block. Must divide `n_embd` evenly.

    - **dropout** (float):
      Dropout probability in embedding layers and residual connections.

    - **do_liors_matrix** (bool):
      If `True`, share weights between the input embedding (`transformer.wte`) and
      the output projection layer (`lm_head`).

    - **complex_mod_time_emb** (bool):
      If `True`, use separate MLPs (`mlp_for_mod_emb`, `mlp_for_time_emb`) to refine
      modality/time embeddings before merging. Otherwise use identity transforms.

    - **dim_feedforward_scaling** (int):
      Scaling factor for the feed-forward sub-layers (e.g., MLP hidden dimension =
      `dim_feedforward_scaling * n_embd`).

    - **add_rms_norm** (bool):
      If `True`, apply RMS norm at certain points within each block and on input queries/keys.

    - **replace_gelu_with_squared_relu** (bool):
      If `True`, replace GeLU activations with `(ReLU(x))^2`.

    - **zero_init_mlp** (bool):
      If `True`, initialize MLP output weights to zero, potentially stabilizing early training.

    ----------
    **Forward Method Arguments**

    :param emb:
      Base token embeddings of shape `[batch_size, seq_len, n_embd]`. Typically generated
      via a separate embedding layer outside this class.

    :param next_mod_emb:
      Target-modality embeddings of shape `[batch_size, seq_len, n_embd]`. Depending on
      `complex_mod_time_emb`, this may be passed through `mlp_for_mod_emb` before combining
      with `emb`.

    :param time_emb:
      Target-time embeddings of shape `[batch_size, seq_len, n_embd]`. Similarly, this may
      be passed through `mlp_for_time_emb`.

    :param ret_embds (bool, optional):
      If `True`, returns both `(logits, final_hidden_states)`. If `False`, returns only the
      logits. Defaults to `False`.

    :param mask (Optional[torch.Tensor]):
      An attention mask of shape `[batch_size, 1, seq_len, seq_len]` used to override
      standard causal masking (e.g., to block attention among certain subsequences).

    ----------
    **Forward Method Returns**

    - **logits** (torch.Tensor):
      A tensor of shape `[batch_size, seq_len, vocab_size]` representing next-token
      probabilities (pre-softmax).
    - **hidden_states** (torch.Tensor, optional):
      A tensor of shape `[batch_size, seq_len, n_embd]` if `ret_embds=True`, containing
      the final hidden representation from the last Transformer block.

    ----------
    **Notes**

    - This class is typically wrapped by a higher-level module that builds the embeddings
      (`emb`, `mod_emb`, `time_emb`) and handles token shifting for next-token prediction.
    - The final line `30 * tanh(logits / 30)` is an optional limiting factor to prevent
      excessively large logits, inspired by some language-modeling strategies.
    - Weight initialization follows a simple normal distribution (`mean=0, std=0.02`) with
      optional additional scaling for certain layers (see `_init_weights`).

    ----------
    **See Also**

    - :class:`Block` for each Transformer block’s architecture
    - :class:`CausalSelfAttention` for the GPT-style causal attention mechanism
    - :class:`MultiModalTransformer` for a higher-level demonstration integrating multiple
      data types and advanced time embeddings.
    """

    def __init__(self, config):
        super().__init__()

        self.config = config
        self.tanh_norm = self.config.tanh_norm

        self.transformer = nn.ModuleDict(dict(
            # wte=nn.Embedding(config.vocab_size, config.n_embd),
            # drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # (5) embedding -> every block skip
        self.embed_skip_connections = getattr(config, "embed_skip_connections", False)
        if self.embed_skip_connections:
            print("doing embed_skip_connections")
            init = float(getattr(config, "embed_skip_init", 0.0))
            # learnable per-layer strength; init=0 is very safe
            self.embed_skip_scale = nn.Parameter(torch.full((config.n_layer,), init))
        else:
            self.embed_skip_scale = None

        # if config.do_liors_matrix:
        #     # weight sharing scheme
        #     self.transformer.wte.weight = self.lm_head.weight

        if config.complex_mod_time_emb:
            n_embd_ = config.n_embd

            scaling = config.embd_scaling
            self.mlp_for_mod_emb = nn.Sequential(
                nn.Linear(n_embd_, scaling * n_embd_),
                nn.GELU(approximate='tanh'),
                nn.Linear(scaling * n_embd_, n_embd_),
                nn.Dropout(config.dropout),
            )
            self.mlp_for_time_emb = nn.Sequential(
                nn.Linear(n_embd_, scaling * n_embd_),
                nn.GELU(approximate='tanh'),
                nn.Linear(scaling * n_embd_, n_embd_),
                nn.Dropout(config.dropout),
            )
        else:
            self.mlp_for_mod_emb = nn.Identity()
            self.mlp_for_time_emb = nn.Identity()

        # a learned embedding which will distinguish it
        # self.nxt_mod_ambd = nn.Parameter(torch.randn(transformer_block_dim))
        # self.nxt_time_ambd = nn.Parameter(torch.randn(transformer_block_dim))

        # init params
        self.apply(self._init_weights)
        self._restore_special_initialization()

    def _restore_special_initialization(self):
        """Restore specialized values overwritten by the generic initializer."""
        with torch.no_grad():
            for block in self.transformer.h:
                if self.config.zero_init_mlp:
                    block.attn.c_proj.weight.zero_()
                    block.mlp.c_proj.weight.zero_()

                if hasattr(block.attn, "v_extra_gate"):
                    block.attn.v_extra_gate.bias.fill_(
                        float(getattr(self.config, "v_extra_gate_init_bias", -2.0))
                    )

                if hasattr(block.attn, "sparse_attn_gate"):
                    block.attn.sparse_attn_gate.bias.fill_(
                        float(getattr(self.config, "sparse_gate_init_bias", 2.0))
                    )

    def _init_weights(self, module):
        """
        Initialize the weights of the model by sampling from a normal distribution.
        What we do here exactly is:
        - For linear layers, we sample from a normal distribution with mean 0 and std 0.02.
        - For embeddings, we sample from a normal distribution with mean 0 and std 0.02.
        - For bias terms, we set them to zero.

        This is a standard initialization scheme for transformer models.
        :param module:
        :return:
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, emb, next_mod_emb, time_emb, time_expanded_full, ret_embds=False, mask=None,
                embds_layers_to_return=None, eval_=False, embeddings_only=False):

        # --- Added: Setup for intermediate embedding extraction ---
        target_layers = set()
        intermediate_embds = {}
        if embds_layers_to_return is not None:
            num_layers = len(self.transformer.h)
            # Validate indices
            for idx in embds_layers_to_return:
                if not (0 <= idx < num_layers):
                    raise ValueError(
                        f"Layer index {idx} in embds_layers_to_return is out of bounds (0 to {num_layers - 1})")
            target_layers = set(embds_layers_to_return)
        # ----------------------------------------------------------

        next_mod_emb = self.mlp_for_mod_emb(next_mod_emb)
        time_emb = self.mlp_for_time_emb(time_emb)

        # Keep both query branches before the transformer and average their contributions.
        emb = emb + ((time_emb + next_mod_emb) / 2.0)

        if self.config.add_rms_norm:
            emb = F.rms_norm(emb, (emb.size(-1),))

        # Save the “input embedding to the stack”
        emb0 = emb

        for i, block in enumerate(self.transformer.h):
            emb = block(emb, mask, eval_=eval_)

            # (5) add embedding skip into every block output
            if self.embed_skip_scale is not None:
                emb = emb + self.embed_skip_scale[i] * emb0

            if i in target_layers:
                intermediate_embds[i] = emb

        # forward the final layernorm and the classifier
        emb = self.transformer.ln_f(emb)

        if embeddings_only:
            return emb

        logits = self.lm_head(emb)  # (B, T, vocab_size)
        logits = self.tanh_norm * torch.tanh(logits / self.tanh_norm)  # Gemma 2-style logit soft-capping.

        # --- Modified: Final return logic to include intermediate_embds ---
        if ret_embds:
            if embds_layers_to_return is not None:
                return logits, emb, intermediate_embds
            return logits, emb  # x is the final hidden state

        else:
            if embds_layers_to_return is not None:
                return logits, intermediate_embds
            return logits


def find_next_nice_number(x, k=128):
    """
    Find the next multiple of k greater than x.
    :param x: an integer
    :param k: the multiple ( a power of 2)
    :return:
    """
    # Starting from the smallest multiple of 8 greater than x
    log_k = int(np.log2(k))
    multiple = k
    while multiple <= x:
        multiple += k

    # We can also look for other powers of two multiples if needed
    # Here we'll check up to 2^7 (128) for demonstration
    for power in [2 ** l for l in range(log_k, log_k + 10)]:
        if x % power != 0:
            closest_multiple = (x // power + 1) * power
            if closest_multiple < multiple:
                multiple = closest_multiple

    return multiple


class ContinuousValueEncoder(nn.Module):
    """
    Creates sinusoidal embeddings for continuous values that have been
    normalized to the range [0, 1]. This allows the model to understand
    the relative position of a value within its modality's range.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

        # Pre-compute the frequency term (div_term) for the sinusoidal functions.
        # This is constant and does not need to be recalculated.
        half_dim = embed_dim // 2
        div_term = torch.exp(torch.arange(0, half_dim, 1).float() * (-math.log(10000.0) / (half_dim - 1)))
        self.register_buffer('div_term', div_term)

    def forward(self, normalized_continuous_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            normalized_continuous_values (torch.Tensor):
                A tensor of continuous values, already normalized to the [0, 1] range.
                Shape: [batch_size, seq_len]

        Returns:
            torch.Tensor: The sinusoidal embeddings for the continuous values.
                          Shape: [batch_size, seq_len, embed_dim]
        """
        # Add a new dimension for the embedding features
        pos = normalized_continuous_values.unsqueeze(-1)  # Shape: [B, T, 1]

        # Create the positional encoding tensor
        pe = torch.zeros(pos.shape[0], pos.shape[1], self.embed_dim, device=pos.device)

        # Apply sin to even indices and cos to odd indices
        pe[:, :, 0::2] = torch.sin(pos * self.div_term)
        pe[:, :, 1::2] = torch.cos(pos * self.div_term)

        return pe


def _stable_softmax_over_token_ids(logits: torch.Tensor, token_ids) -> torch.Tensor:
    """Return a stable softmax restricted to absolute vocabulary token IDs."""
    token_ids_tensor = torch.as_tensor(token_ids, dtype=torch.long, device=logits.device)
    if token_ids_tensor.numel() == 0:
        return logits.new_empty((*logits.shape[:-1], 0))

    selected_logits = logits.index_select(-1, token_ids_tensor)
    selected_max = torch.amax(selected_logits, dim=-1, keepdim=True)
    exp_values = (selected_logits - selected_max).exp()
    denominator = exp_values.sum(dim=-1, keepdim=True).clamp_min(1e-15)
    return exp_values / denominator


class MultiModalTransformer(nn.Module):
    """
    A unified Transformer-based model for multi-modal, time-indexed sequence modeling
    with optional continuous token embeddings, modality embeddings, and advanced
    temporal embeddings.

    This class integrates multiple design choices to accommodate heterogeneous data
    modalities (e.g., lab tests, genomic data, wearable measurements), continuous or
    categorical variables, and rich time features. Internally, it wraps a GPT-like
    network for autoregressive modeling but extends it with:

    1. **Modality Embeddings**: A learned embedding to identify which modality each token
       belongs to (e.g., “glucose measurement” vs. “dietary event”).
    2. **Time Embeddings**: A set of learned embeddings (minute, hour, month, etc.)
       that can be fused into the token representations.
    3. **Positional Encodings**:
       - Standard sinusoidal positional encoding for the sequence index (optional).
       - Optional additional sinusoidal embeddings for time columns (e.g., day-of-week).
    4. **Loss Computations**: Includes standard next-token cross-entropy plus optional
       soft-label Gaussian expansions, inter-modality penalty for top logits, and a
       smoothness regularization over embeddings of binned continuous variables.

    The forward pass outputs logits over a shared vocabulary, allowing next-token prediction
    across all modalities in a single generative framework.

    ----------
    **Key Arguments**

    - **num_modalities** (int):
      Number of distinct modalities (e.g., labs, diet, medications). A special index is
      reserved for padding/masked tokens.

    - **vocab_size** (int):
      Size of the overall (merged) vocabulary covering all discrete tokens from all modalities.
      This may be rounded up to a "nice" multiple of 128 for efficiency.

    - **mask_modality_val** (int):
      The integer "padding" (modality) value used to mark positions that do not contain data.

    - **temporal_vocab_size** (List[int]):
      A list giving the maximum discrete size for each time feature (e.g., minute, hour, day-of-week).
      Each entry is used to initialize an `nn.Embedding` for the corresponding time dimension.

    - **max_seq_length** (int):
      Maximum allowable sequence length (context window) for the model. Used directly to
      construct positional encodings.

    - **embed_dim** (int):
      Size of the token embeddings and hidden vectors inside the Transformer layers.

    - **num_heads** (int):
      Number of attention heads in each Transformer block.

    - **config** (omegaconf.DictConfig or dict):
      A dictionary-like object containing various model and training flags (e.g., dropout rate,
      feedforward dimension scaling, custom augmentation rates, etc.). Critical for controlling
      optional features like `soft_labels`, `add_extra_loss_for_top_logits_from_other_modalities`,
      `temporal_modeling`, etc.

    - **num_layers** (int):
      Number of Transformer layers (blocks) to stack.

    - **dropout** (float):
      Probability for dropout in embeddings and intermediate layers.

    - **dim_feedforward_scaling** (int):
      Factor to scale the feed-forward dimension in each Transformer block. E.g., if
      `embed_dim=64` and `dim_feedforward_scaling=4`, the MLP hidden size would be 256.

    - **vals_per_modality** (Dict[str, List[int]]):
      Map from modality-name to the valid token IDs for that modality. Used for
      regularization (e.g., Gaussian or top-logit checks).

    - **modality_name_to_number** (Dict[str, int]):
      Maps each modality name to its integer ID.

    - **cum_base_value_per_modality** (Dict[str, int]):
      Maps each modality name to a “cumulative base” offset in the global vocabulary.
      Useful for quickly checking which token IDs belong to which modality.

    - **range_per_modality_num** (Dict[int, Tuple[int, int]]):
      Maps a modality ID to an inclusive ``[start, end]`` token ID range in the global vocabulary.

    - **cat_cols** (List[str]):
      List of modality names that are strictly categorical (i.e., non-binned). The model
      may handle these differently in certain loss components (e.g. skipping soft labels).

    - **mod2bininfo** (Dict[str, Tuple[np.ndarray, np.ndarray]]):
      For continuous modalities, stores absolute global token IDs with their bin midpoints,
      used to convert predicted distributions to real-number predictions. E.g., a glucose
      token might be mapped to a bin centered at 95.0 mg/dL.

    - **temporal_modeling** (bool):
      If `True`, each time feature (e.g., hour, minute, day-of-week) is embedded via
      `nn.Embedding` and summed into the main token representation.

    - **modality_token** (bool):
      If `True`, a learned embedding vector for each modality ID is added to the token
      representation.

    - **temporal_positional_encodings** (bool):
      If `True`, additional sinusoidal embeddings of each time feature are concatenated
      to the token representation.

    ----------
    **Inputs to `.forward(...)`**

    :param tokens:
        A tensor of shape `[batch_size, seq_len]`, containing token IDs (discrete or binned).
        For an autoregressive next-token task, typically tokens[:, :-1] are fed in, and tokens[:, 1:]
        serve as the training targets.

    :param modalities:
        A tensor of shape `[batch_size, seq_len + 1]`. Entry ``i + 1`` provides the modality
        of the token predicted from input token ``i``. Positions that are masked/padded have
        `mask_modality_val`.

    :param time_expanded:
        A tensor of shape `[batch_size, seq_len + 1, num_time_features]`. Entry ``i + 1``
        provides the timestamp of the token predicted from input token ``i``. These features
        may be used for learned time embeddings or sinusoidal expansions.

    :param return_embeddings (bool, optional):
        If `True`, returns both logits and the final hidden embeddings (the output of the
        last Transformer block). Defaults to `False`.

    :param embeddings_only (bool, optional):
        If `True`, returns the final hidden embeddings without materializing the vocabulary
        logits. This exporter-oriented path is mutually exclusive with `return_embeddings`
        and `embds_layers_to_return`. Defaults to `False`.

    :param mask (Optional[torch.Tensor]):
        An attention mask of shape `[batch_size, 1, seq_len, seq_len]` or `[batch_size, seq_len, seq_len]`.
        If provided, it overrides the default causal mask, enabling specialized attention patterns
        (e.g., partial blocking in “longitudinal” scenarios).

    ----------
    **Outputs**

    :return:
      - **logits** (torch.Tensor):
        If `return_embeddings=False`, returns a 3D tensor `[batch_size, seq_len, vocab_size]`
        representing next-token logits for each position.
      - **(logits, hidden_states)** (Tuple[torch.Tensor, torch.Tensor]):
        If `return_embeddings=True`, returns a tuple where `logits` is as above, and
        `hidden_states` is the final hidden representation of shape `[batch_size, seq_len, embed_dim]`.
      - **hidden_states** (torch.Tensor):
        If `embeddings_only=True`, returns only the final hidden representation.

    ----------
    **Model Architecture Overview**

    1. **Token Embeddings**:
       An `nn.Embedding(vocab_size, embed_dim)` to map each token ID into an `embed_dim`-dim vector.

    2. **Standard Positional Encoding** (if enabled via `config.reg_positional_encodings`):
       A sinusoidal positional encoding up to `max_seq_length` is added to the token representation.

    3. **Modality Embeddings**:
       If `modality_token=True`, an additional `nn.Embedding(num_modalities + 1, embed_dim)` is
       added to indicate each token’s modality.

    4. **Time Embeddings** (if `temporal_modeling=True`):
       One embedding table per time feature (minute, hour, etc.), each of shape
       `[temporal_vocab_size[i], embed_dim]`. These embeddings get summed into the main token representation.

    5. **(Optional) Additional Sinusoidal Time Encodings** (`temporal_positional_encodings=True`):
       A small set of 2D expansions (sin, cos) for each time dimension is concatenated
       onto the token representation. This can add up to +12 hidden features if 6 time
       fields are used.

    6. **GPT Backbone**:
       A smaller, customized GPT-like Transformer (`GPT`) with:
       - Multi-head causal self-attention
       - MLP feed-forward layers with configurable scaling
       - Shared embedding weights between the input embedding and output projection
         (`config.do_liors_matrix`).

    7. **Output Layer**:
       A linear head mapping from hidden dimension to `vocab_size`. If `do_liors_matrix=True`,
       the same matrix is used as the input embedding.

    ----------
    **Training & Loss**
    The class provides helper methods to compute next-token cross-entropy with multiple
    optional components:
    - **Soft Labels** (`soft_labels=True`): Expands the target token into a small Gaussian
      distribution around its integer bin index, encouraging smoother transitions.
    - **Inter-Modality Penalty** (`add_extra_loss_for_top_logits_from_other_modalities`): Adds
      a penalty when the top-predicted token belongs to a different modality than the ground truth.
    - **Gaussian Embedding Regularization** (`regularize_initial_embds_with_gaussians`): Encourages
      binned embeddings to be smoothly arranged on the embedding manifold.

    The method `calculate_loss(...)` returns:
      1. The final scalar loss (to be backpropagated).
      2. A dictionary of per-modality cross-entropy losses.
      3. Accuracy metrics (or relevant stats) per modality.
      4. Additional supporting metrics (MSE, MAE, correlations) for continuous variables.

    ----------
    **configure_optimizers(...)**
    The class also includes a helper method to set up parameter groups for decayed vs.
    non-decayed parameters (biases, layernorm weights, etc.) and returns an AdamW or
    alternative optimizer, based on your `config.optimizer` setting.

    ----------
    **Notes**

    - This model is designed for *autoregressive next-token prediction*, but can be adapted
      for other tasks (e.g. masked prediction). Some methods (like `sample_from_logits(...)`)
      illustrate how to sample from the model’s distribution in a multi-modal context.
    - Special care is taken to handle large sequences (e.g., 15k tokens) by optionally
      clipping context length and by providing memory-efficient attention (depending on
      PyTorch version).
    - The class’s internal references to `config` allow advanced modifications (e.g.,
      teacher-forcing vs. free-running, partial attention blocking for data augmentation).
      Users can turn these on or off by toggling keys in the config dictionary.

    ----------
    **References**
    - Vaswani et al., "Attention Is All You Need" (2017)
    - GPT: Radford et al. (2018-2021)

    ----------
    **See Also**
    - :class:`GPT` for the underlying Transformer block definition
    - :class:`CausalSelfAttention` for the core multi-head attention logic
    """

    def __init__(self,
                 num_modalities,
                 vocab_size,
                 mask_modality_val,
                 temporal_vocab_size,
                 max_seq_length,
                 embed_dim,
                 num_heads,
                 config,
                 num_layers,
                 dropout=0.1,
                 dim_feedforward_scaling=4,
                 vals_per_modality={},
                 modality_name_to_number={},
                 number_to_modality_name={},
                 cum_base_value_per_modality={},
                 range_per_modality_num={},
                 cat_cols=[],
                 mod2bininfo={},
                 bins={},
                 mod2stats={},
                 fabric=None,
                 continuous_min_max_stats={},
                 temporal_modeling=True,
                 modality_token=True,
                 temporal_positional_encodings=True
                 ):
        """
        the transformer model that will be used for the CGM and diet modeling
        :param num_modalities: how many modalities we have
        :param vocab_size: the size of the vocabulary (overiden to be 768 since its a nice number)
        :param temporal_vocab_size: the size of the temporal vocabularies (minute, hour, month, day of week)
        :param max_seq_length: the maximum sequence length
        :param embed_dim: embed_dim
        :param num_heads: num_heads
        :param num_layers: num_layers
        :param dropout: dropout
        :param dim_feedforward_scaling: dim_feedforward_scaling
        :param temporal_modeling: whether to model the time features as learned vectors to add to the embeddings
        :param modality_token: whether to add a modality token to the embeddings (like temporal modeling)
        :param temporal_positional_encodings: whether to add positional encodings for the time features which are
        engeineered to be like the regular positional encodings, but for the time features - minute, hour, month, day of week
        """

        super().__init__()
        self.positional_encoding = None
        self.temporal_modeling = temporal_modeling
        self.modality_token = modality_token
        self.temporal_positional_encodings = temporal_positional_encodings
        self.config = config
        self.num_modalities = num_modalities
        self.mask_modality_val = mask_modality_val

        self.vals_per_modality = vals_per_modality
        self.modality_name_to_number = modality_name_to_number
        self.number_to_modality_name = number_to_modality_name
        self.cum_base_value_per_modality = cum_base_value_per_modality
        self.range_per_modality_num = range_per_modality_num
        self.cat_cols = cat_cols
        self.mod2bininfo = mod2bininfo
        self.mod2stats = mod2stats
        self.fabric = fabric
        self.bins = bins
        self.continuous_min_max_stats = continuous_min_max_stats

        if self.temporal_positional_encodings:
            embed_dim -= 12

        num = self.config.continuous_pe_base_dim
        # if not mlp than we need to use embed_dim
        if not self.config.use_modality_specific_mlp_for_cont_pe:
            num = embed_dim
        self.continuous_encoder = ContinuousValueEncoder(num)

        print(f"vocab size is {vocab_size}")
        old_vocab_size = vocab_size
        # Leave room for the sink (old_vocab_size) and padding (old_vocab_size + 1) IDs.
        vocab_size = find_next_nice_number(old_vocab_size + 1, 128)
        print(f"vocab size is {vocab_size}")

        self.vocab_size = vocab_size
        self.old_vocab_size = old_vocab_size

        print(f" vocab_size: {vocab_size}, embed_dim: {embed_dim}, num_heads: {num_heads}, num_layers: {num_layers}, ")

        if self.config.use_learned_token_embds:
            self.embeddings = nn.Embedding(vocab_size, embed_dim, padding_idx=self.old_vocab_size + 1)

        self.embed_dim = embed_dim

        self.SINK_TOKEN_ID_TOKEN = old_vocab_size

        self.get_positional_encoding(max_seq_length, embed_dim)

        if self.temporal_positional_encodings:
            embed_dim += 12

        self.embedding_dim = embed_dim
        if self.config.modality_token:
            self.modality_embedding = nn.Embedding(num_modalities + 2, embed_dim, padding_idx=self.num_modalities)
        self.SINK_TOKEN_ID_MOD = num_modalities + 1

        if self.config.get("use_LLM_mod_text_embd", False):
            # get data/medical_embeddings_modern_BERT_bio.csv
            print("Using LLM modality text embeddings.  ")

            path = self.config['llm_embeddings_path']

            # 1. Load the pre-computed embeddings from the CSV file.
            llm_embeddings_df = pd.read_csv(
                path,
                index_col=0
            ).astype(np.float32)

            # 2. print dim
            llm_embed_dim = llm_embeddings_df.shape[1]
            print(f"Loaded LLM embeddings with dimension: {llm_embeddings_df.shape[1]}")

            # 3. print shape
            print(f"LLM embeddings DataFrame shape: {llm_embeddings_df.shape}")

            # 4. Prepare the final weight matrix for our new modality embedding layer.
            #    The size is (num_modalities + 2) to account for the padding and sink tokens.
            final_modality_weights = torch.zeros(self.num_modalities + 2, llm_embeddings_df.shape[0])

            # Counter for tracking how many modalities were successfully matched.
            found_count = 0

            # 5. Iterate through all modalities known to the model and populate the weight matrix.
            for mod_name, mod_num in self.modality_name_to_number.items():
                if mod_name in llm_embeddings_df.columns:
                    # a. Get the pre-computed LLM embedding vector.
                    llm_vector = torch.tensor(llm_embeddings_df[mod_name].values)

                    # c. Place the projected vector into the correct row of our weight matrix.
                    final_modality_weights[mod_num] = llm_vector
                    found_count += 1
                else:
                    # If a modality name is not found in the CSV, its embedding will remain zeros.
                    # A random initialization could be an alternative here.
                    print(
                        f"Warning: No pre-trained embedding found for modality '{mod_name}'. It will be initialized to zero.")

            print(
                f"Successfully matched and projected {found_count} out of {len(self.modality_name_to_number)} modalities.")

            # 6. Replace the randomly initialized LLM_modality_embedding layer with our new one.
            self.LLM_modality_embedding = nn.Embedding(self.num_modalities + 2, llm_embeddings_df.shape[0],
                                                       padding_idx=self.num_modalities)

            # 7. Load the prepared weights into the layer.
            self.LLM_modality_embedding.weight.data.copy_(final_modality_weights)

            # 8. Freeze the embedding layer weights, as they are pre-trained and should not be updated.
            self.LLM_modality_embedding.weight.requires_grad = False
            print("Replaced modality embedding layer with frozen, projected LLM embeddings.")

            # 9. create a MLP from llm_embeddings_df.shape[0] to embed_dim
            self.llm_embedding_mlp = nn.Linear(llm_embeddings_df.shape[0], embed_dim)

        if self.config.temporal_modeling:
            self.minute_embedding = nn.Embedding(temporal_vocab_size[2], embed_dim)
            self.hour_embedding = nn.Embedding(temporal_vocab_size[1], embed_dim)
            self.month_embedding = nn.Embedding(temporal_vocab_size[3], embed_dim)
            self.day_of_week_embedding = nn.Embedding(temporal_vocab_size[0], embed_dim)
            self.year_embedding = nn.Embedding(temporal_vocab_size[4], embed_dim)
            self.day_of_month_embedding = nn.Embedding(temporal_vocab_size[5], embed_dim)
            self.sleep_embedding = nn.Embedding(temporal_vocab_size[6], embed_dim)

        self.SINK_TOKEN_ID_TIME = 0

        def get_unlearned_temporal_positional_encoding(max_seq_length, embedding_dim):
            if "fabric" in globals():
                print(f"rank: {fabric.global_rank}: creating positional encoding:\nmax_seq_length: {max_seq_length}, "
                      f"embedding_dim: {embedding_dim}")

            position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))
            positional_encoding = torch.zeros(max_seq_length, embedding_dim)
            positional_encoding[:, 0::2] = torch.sin(position * div_term)
            positional_encoding[:, 1::2] = torch.cos(position * div_term)

            return positional_encoding

        if self.config.yoads_temporal_enconding:
            self.minute_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[2],
                                                                                         embed_dim // 8)
            self.hour_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[1],
                                                                                       embed_dim // 8)
            self.month_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[3],
                                                                                        embed_dim // 8)
            self.day_of_week_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[0],
                                                                                              embed_dim // 8)
            self.year_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[4],
                                                                                       embed_dim // 8)
            self.day_of_month_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[5],
                                                                                               embed_dim // 8)
            self.sleep_positional_encoding = get_unlearned_temporal_positional_encoding(temporal_vocab_size[6],
                                                                                        embed_dim // 8)

            # a learned embedding which will distinguish it
            self.ambd = nn.Parameter(torch.randn(embed_dim))

        # Initialize layers for Age and Gender Positional Encodings
        self.add_age_gender_as_pe = self.config.add_age_gender_as_pe

        if self.add_age_gender_as_pe:
            print("Age and Gender PE enabled.")
            self.age_positional_encoding = get_unlearned_temporal_positional_encoding(365 * 200, embed_dim)
            self.gender_positional_encoding = get_unlearned_temporal_positional_encoding(2, embed_dim)

            self.age_learned = nn.Parameter(torch.randn(embed_dim))
            self.gender_learned = nn.Parameter(torch.randn(embed_dim))

            pass

        @dataclass
        class GPTConfig():
            block_size: int = 0
            vocab_size: int = 0
            n_layer: int = 0
            n_head: int = 0
            n_embd: int = 0
            dropout: float = 0
            tanh_norm: float = config.tanh_norm
            do_liors_matrix: bool = config.do_liors_matrix
            complex_mod_time_emb: bool = config.complex_mod_time_emb
            dim_feedforward_scaling: int = config.dim_feedforward_scaling
            embd_scaling: int = config.embd_scaling
            replace_gelu_with_squared_relu: bool = config.replace_gelu_with_squared_relu
            add_rms_norm: bool = config.add_rms_norm
            zero_init_mlp: bool = config.zero_init_mlp
            n_value_extras: int = config.n_value_extras
            v_extra_gate_init_bias: float = config.v_extra_gate_init_bias
            sparse_gate_init_bias: float = config.sparse_gate_init_bias
            embed_skip_init: float = config.embed_skip_init

        gpt_config = GPTConfig()
        gpt_config.block_size = max_seq_length
        gpt_config.vocab_size = vocab_size
        gpt_config.n_layer = num_layers
        gpt_config.n_head = num_heads
        gpt_config.n_embd = embed_dim
        gpt_config.dropout = dropout

        gpt_config.use_value_extras = self.config.use_value_extras
        gpt_config.use_sparse_attn_gate = self.config.use_sparse_attn_gate
        gpt_config.embed_skip_connections = self.config.embed_skip_connections

        # get time_dim_order from config

        self.transformer_encoder = GPT(gpt_config)

        self.modality_specific_cont_pe_mlps = None
        if self.config.get("use_modality_specific_mlp_for_cont_pe", False):
            print("Using modality-specific MLPs for continuous positional encodings. ")
            self.modality_specific_cont_pe_mlps = nn.ModuleDict()

            # Identify continuous modalities (those with bin info)
            continuous_modalities = self.mod2bininfo.keys()

            for mod_name in continuous_modalities:
                # Create a simple 2-layer MLP for each continuous modality
                # It will map from embed_dim to embed_dim
                mlp = nn.Sequential(
                    nn.Linear(self.config.continuous_pe_base_dim, self.embed_dim // 4),
                    nn.GELU(approximate='tanh'),
                    nn.Linear(self.embed_dim // 4, self.embed_dim // 2),
                    nn.GELU(approximate='tanh'),
                    nn.Linear(self.embed_dim // 2, self.embed_dim)
                )
                mod_num = self.modality_name_to_number[mod_name]

                # Add it to our ModuleDict with the modality name as the key
                self.modality_specific_cont_pe_mlps[str(mod_num)] = mlp


    def get_positional_encoding(self, max_seq_length, embedding_dim):
        # if max_seq_length if less than 20_000 make it so
        max_seq_length = max(max_seq_length, 20_000)

        # broadcast max_seq_length from src 0
        # max_seq_length = self.fabric.broadcast(max_seq_length, 0)
        if "fabric" in globals():
            original_print(
                f"rank: {fabric.global_rank}: creating positional encoding:\nmax_seq_length: {max_seq_length}, "
                f"embedding_dim: {embedding_dim}")

        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))
        self.positional_encoding = torch.zeros(max_seq_length, embedding_dim)
        self.positional_encoding[:, 0::2] = torch.sin(position * div_term)
        self.positional_encoding[:, 1::2] = torch.cos(position * div_term)
        # self.register_buffer('positional_encoding', pe)

    def apply_modality_specific_positional_encoding(self, tokens, modalities, pos_encodings):
        """
        This function will take the positional encodings and will apply them to the tokens based on the modality
        Meaning that for each token, if the modality is 0, we will take the positional encoding of the last modality 0 token
        and apply it to the current token. If the modality is not 0, we will apply the positional encoding of the last modality 0 token.

        What this effectively does is that it will make time not move for diet tokens, and only move for glucose tokens
        :param tokens:
        :param modalities:
        :param pos_encodings:
        :return:
        """
        seq_length = tokens.shape[1]
        modality_specific_encodings = torch.zeros_like(pos_encodings)

        last_modality_0_encoding = None
        for i in range(seq_length):
            if modalities[0, i] == 0:  # Check if the current modality is 0
                last_modality_0_encoding = pos_encodings[i]
            if last_modality_0_encoding is not None:
                modality_specific_encodings[i] = last_modality_0_encoding

        return modality_specific_encodings

    def temporal_positional_encoding(self, time_expanded):
        minute = time_expanded[:, :, 2]
        hour = time_expanded[:, :, 1]
        month = time_expanded[:, :, 3]
        day_of_week = time_expanded[:, :, 0]
        year = time_expanded[:, :, 4]
        day_of_month = time_expanded[:, :, 5]

        minute_enc = torch.stack([torch.sin(minute * (2 * np.pi / 4)),
                                  torch.cos(minute * (2 * np.pi / 4))], dim=-1)
        hour_enc = torch.stack([torch.sin(hour * (2 * np.pi / 24)),
                                torch.cos(hour * (2 * np.pi / 24))], dim=-1)
        month_enc = torch.stack([torch.sin(month * (2 * np.pi / 12)),
                                 torch.cos(month * (2 * np.pi / 12))], dim=-1)
        day_of_week_enc = torch.stack([torch.sin(day_of_week * (2 * np.pi / 7)),
                                       torch.cos(day_of_week * (2 * np.pi / 7))], dim=-1)
        year_enc = torch.stack([torch.sin(year * (2 * np.pi / 365)),
                                torch.cos(year * (2 * np.pi / 365))], dim=-1)
        day_of_month_enc = torch.stack([torch.sin(day_of_month * (2 * np.pi / 31)),
                                        torch.cos(day_of_month * (2 * np.pi / 31))], dim=-1)

        positional_encodings = torch.cat([minute_enc, hour_enc, month_enc, day_of_week_enc, year_enc, day_of_month_enc],
                                         dim=-1)
        return positional_encodings

    def _prepend_sink_inputs(self, tokens, continuous_tokens, modalities, time_expanded, mask):
        """Prepend the dedicated sink while preserving shifted-query alignment."""
        original_seq_len = tokens.shape[1]
        valid_query_rows = modalities[:, 1:original_seq_len + 1] != self.mask_modality_val

        tokens = torch.cat(
            (torch.full_like(tokens[:, :1], self.SINK_TOKEN_ID_TOKEN), tokens), dim=1
        )
        continuous_tokens = torch.cat(
            (torch.zeros_like(continuous_tokens[:, :1]), continuous_tokens), dim=1
        )
        modalities = torch.cat(
            (torch.full_like(modalities[:, :1], self.SINK_TOKEN_ID_MOD), modalities), dim=1
        )
        time_expanded = torch.cat(
            (torch.full_like(time_expanded[:, :1], self.SINK_TOKEN_ID_TIME), time_expanded), dim=1
        )

        if mask is not None:
            # Boolean masks mark allowed keys; float masks are additive biases.
            pad_value = False if mask.dtype == torch.bool else float('-inf')
            allow_value = True if mask.dtype == torch.bool else 0.0
            mask = F.pad(mask, (1, 0, 1, 0), mode='constant', value=pad_value)
            mask[..., 0, 0] = allow_value

            sink_column = mask[..., 1:, 0]
            expanded_valid_rows = valid_query_rows
            while expanded_valid_rows.ndim < sink_column.ndim:
                expanded_valid_rows = expanded_valid_rows.unsqueeze(1)
            mask[..., 1:, 0] = torch.where(
                expanded_valid_rows,
                torch.full_like(sink_column, allow_value),
                sink_column,
            )

        return tokens, continuous_tokens, modalities, time_expanded, mask

    def _build_continuous_value_embedding(self, continuous_tokens, modalities, seq_len):
        """Encode continuous values only at recognized continuous positions."""
        scaled_normalized_canvas = torch.zeros(
            continuous_tokens.shape[0],
            seq_len,
            device=continuous_tokens.device,
            dtype=continuous_tokens.dtype,
        )
        continuous_position_mask = torch.zeros_like(scaled_normalized_canvas, dtype=torch.bool)

        for mod_name, stats in self.continuous_min_max_stats.items():
            mod_num = self.modality_name_to_number.get(mod_name)
            if mod_num is None:
                continue

            mod_mask = modalities[:, :seq_len] == mod_num
            continuous_position_mask |= mod_mask
            if not mod_mask.any():
                continue

            min_val, max_val = stats['min'], stats['max']
            range_val = max_val - min_val
            if range_val < 1e-6:
                continue

            normalized = (continuous_tokens[:, :seq_len][mod_mask] - min_val) / range_val
            scaled_normalized_canvas[mod_mask] = torch.clamp(normalized, 0.0, 1.0) * 1000

        continuous_pe = self.continuous_encoder(scaled_normalized_canvas.float())
        position_mask = continuous_position_mask.unsqueeze(-1)
        if not self.config.use_modality_specific_mlp_for_cont_pe:
            return continuous_pe * position_mask.to(continuous_pe.dtype)

        processed_continuous_pe = torch.zeros(
            (*continuous_pe.shape[:-1], self.embed_dim),
            device=continuous_pe.device,
            dtype=continuous_pe.dtype,
        )
        for mod_num, mlp in self.modality_specific_cont_pe_mlps.items():
            modality_mask = modalities[:, :seq_len] == int(mod_num)
            if not modality_mask.any():
                continue

            input_pe_for_mlp = torch.zeros_like(continuous_pe)
            input_pe_for_mlp[modality_mask] = continuous_pe[modality_mask]
            processed = mlp(input_pe_for_mlp)
            processed = processed * modality_mask.unsqueeze(-1).to(processed.dtype)
            processed_continuous_pe = processed_continuous_pe + processed

        return processed_continuous_pe * position_mask.to(processed_continuous_pe.dtype)

    def _build_demographic_embedding(self, tokens, modalities, time_expanded, seq_len, embedding_template):
        """Build the existing age/gender contribution with per-row gender validation."""
        batch_size = embedding_template.shape[0]
        device = embedding_template.device
        modalities_in = modalities[:, :seq_len]
        time_expanded_in = time_expanded[:, :seq_len]

        birth_mod_num = self.modality_name_to_number.get('birth_event', -1)
        gender_mod_num = self.modality_name_to_number.get('gender', -1)
        gender_at_birth_mod_num = self.modality_name_to_number.get('gender_at_birth', -1)

        is_birth_event = modalities_in == birth_mod_num
        is_gender_event = modalities_in == gender_mod_num
        is_gender_ab_event = modalities_in == gender_at_birth_mod_num

        first_birth_indices = torch.argmax(is_birth_event.int(), dim=1)
        first_gender_indices = torch.argmax(is_gender_event.int(), dim=1)
        first_gender_ab_indices = torch.argmax(is_gender_ab_event.int(), dim=1)

        has_birth = is_birth_event.any(dim=1)
        has_gender = is_gender_event.any(dim=1)
        has_gender_ab = is_gender_ab_event.any(dim=1)

        gender_pe = torch.zeros_like(embedding_template)
        use_gender_ab_fallback = (~has_gender) & has_gender_ab
        has_any_gender_info = has_gender | use_gender_ab_fallback

        if has_any_gender_info.any():
            final_indices = first_gender_indices.clone()
            final_indices[use_gender_ab_fallback] = first_gender_ab_indices[use_gender_ab_fallback]

            batch_bases = torch.zeros((batch_size,), device=device, dtype=torch.long)
            if gender_mod_num != -1:
                gender_base = self.cum_base_value_per_modality[gender_mod_num] + 1
                batch_bases[has_gender] = gender_base
            if gender_at_birth_mod_num != -1:
                gender_ab_base = self.cum_base_value_per_modality[gender_at_birth_mod_num] + 1
                batch_bases[use_gender_ab_fallback] = gender_ab_base

            candidate_rows = has_any_gender_info.nonzero(as_tuple=False).squeeze(1)
            candidate_indices = final_indices[candidate_rows]
            candidate_tokens = torch.gather(
                tokens[candidate_rows], 1, candidate_indices.view(-1, 1)
            ).squeeze(1)
            candidate_values = candidate_tokens - batch_bases[candidate_rows]
            valid_candidate_values = (candidate_values >= 0) & (candidate_values <= 1)

            if not valid_candidate_values.all():
                invalid_values = candidate_values[~valid_candidate_values]
                original_print(
                    f"Rank {self.fabric.global_rank}--- ignoring {invalid_values.numel()} gender value(s) "
                    f"outside 0-1: min={invalid_values.min().item()} max={invalid_values.max().item()}"
                )

            valid_rows = candidate_rows[valid_candidate_values]
            if valid_rows.numel() > 0:
                valid_values = candidate_values[valid_candidate_values]
                gender_tensor = valid_values.view(-1, 1).expand(-1, seq_len)
                valid_gender_pe = self.gender_positional_encoding.to(device)[gender_tensor.long()]
                gender_pe[valid_rows] = (valid_gender_pe + self.gender_learned) / 2

        birth_time_from_event = torch.gather(
            time_expanded_in,
            1,
            first_birth_indices.view(batch_size, 1, 1).expand(-1, -1, time_expanded_in.shape[2]),
        ).squeeze(1)
        birth_time_from_start = time_expanded_in[:, 0, :]
        birth_time_features = torch.where(
            has_birth.unsqueeze(1).expand_as(birth_time_from_event),
            birth_time_from_event,
            birth_time_from_start,
        )

        birth_years = birth_time_features[:, 4].float()
        birth_months = birth_time_features[:, 3].float()
        birth_days = birth_time_features[:, 5].float()
        current_years = time_expanded_in[:, :, 4].float()
        current_months = time_expanded_in[:, :, 3].float()
        current_days = time_expanded_in[:, :, 5].float()
        age_in_years = (
            current_years - birth_years.unsqueeze(1)
            + (current_months - birth_months.unsqueeze(1)) / 12.0
            + (current_days - birth_days.unsqueeze(1)) / 365.25
        )
        if (age_in_years > 100).any():
            original_print("Warning: calculated age exceeds 100 years.")
        age_in_years = age_in_years.clamp_min(0)

        age_in_days = (age_in_years * 365.25).long().clamp(
            0, self.age_positional_encoding.shape[0] - 1
        )
        age_pe = self.age_positional_encoding.to(device)[age_in_days]
        age_pe[~has_birth] = 0.0
        age_pe = (age_pe + self.age_learned) / 2
        return (age_pe + gender_pe) / 2

    def _build_modality_embeddings(self, modalities, seq_len, dtype):
        """Return the modality context contribution and full shifted-query tensor."""
        context_contribution = None
        full_modality_embeddings = None

        if self.modality_token:
            learned_modality_embeddings = self.modality_embedding(modalities)
            full_modality_embeddings = learned_modality_embeddings
            context_contribution = learned_modality_embeddings[:, :seq_len]

        if self.config.use_LLM_mod_text_embd:
            llm_modality_embeddings = self.llm_embedding_mlp(self.LLM_modality_embedding(modalities))
            if full_modality_embeddings is None:
                full_modality_embeddings = llm_modality_embeddings
                context_contribution = llm_modality_embeddings[:, :seq_len]
            else:
                full_modality_embeddings = full_modality_embeddings + llm_modality_embeddings
                context_contribution = context_contribution + llm_modality_embeddings[:, :seq_len]

        if full_modality_embeddings is None:
            full_modality_embeddings = torch.zeros(
                modalities.shape[0], seq_len + 1, self.embedding_dim,
                device=modalities.device, dtype=dtype,
            )
            context_contribution = full_modality_embeddings[:, :seq_len]

        return context_contribution, full_modality_embeddings

    def _build_time_embeddings(self, time_expanded, seq_len, dtype):
        """Return the time context contribution and full shifted-query tensor."""
        context_contribution = None
        full_time_embeddings = None
        year_indices = time_expanded[:, :, 4]

        if self.temporal_modeling:
            max_year_index = year_indices.max()
            if max_year_index > self.year_embedding.num_embeddings - 1:
                if self.training:
                    raise ValueError(
                        f"Year index is out of range : {max_year_index.item()} "
                        f"should be less than {self.year_embedding.num_embeddings}"
                    )
                year_indices = year_indices.clamp(max=self.year_embedding.num_embeddings - 1)

            learned_time_embeddings = (
                self.minute_embedding(time_expanded[:, :, 2])
                + self.hour_embedding(time_expanded[:, :, 1])
                + self.month_embedding(time_expanded[:, :, 3])
                + self.day_of_week_embedding(time_expanded[:, :, 0])
                + self.year_embedding(year_indices)
                + self.day_of_month_embedding(time_expanded[:, :, 5])
                + self.sleep_embedding(time_expanded[:, :, 6])
            ) / 7
            full_time_embeddings = learned_time_embeddings
            context_contribution = learned_time_embeddings[:, :seq_len]

        if self.config.yoads_temporal_enconding:
            minute_encoding = self.minute_positional_encoding[time_expanded[:, :, 2].long()]
            hour_encoding = self.hour_positional_encoding[time_expanded[:, :, 1].long()]
            month_encoding = self.month_positional_encoding[time_expanded[:, :, 3].long()]
            day_of_week_encoding = self.day_of_week_positional_encoding[time_expanded[:, :, 0].long()]
            year_encoding = self.year_positional_encoding[year_indices.long()]
            day_of_month_encoding = self.day_of_month_positional_encoding[time_expanded[:, :, 5].long()]
            sleep_encoding = self.sleep_positional_encoding[time_expanded[:, :, 6].long()]
            empty_encoding = torch.zeros_like(sleep_encoding)
            yoad_time_embeddings = torch.cat(
                [minute_encoding, hour_encoding, month_encoding, day_of_week_encoding,
                 year_encoding, day_of_month_encoding, sleep_encoding, empty_encoding],
                dim=-1,
            )
            yoad_time_embeddings = yoad_time_embeddings + self.ambd

            if full_time_embeddings is None:
                full_time_embeddings = yoad_time_embeddings
                context_contribution = yoad_time_embeddings[:, :seq_len]
            else:
                full_time_embeddings = (full_time_embeddings + yoad_time_embeddings) / 2
                context_contribution = context_contribution + yoad_time_embeddings[:, :seq_len]

        if full_time_embeddings is None:
            full_time_embeddings = torch.zeros(
                time_expanded.shape[0], seq_len + 1, self.embedding_dim,
                device=time_expanded.device, dtype=dtype,
            )
            context_contribution = full_time_embeddings[:, :seq_len]

        return context_contribution, full_time_embeddings

    def forward(self, tokens, continuous_tokens, modalities, time_expanded, return_embeddings=False,
                embds_layers_to_return=None, mask=None, eval_=False, rank=0, it=0,
                embeddings_only=False):

        if embeddings_only and (
            return_embeddings or embds_layers_to_return is not None
        ):
            raise ValueError(
                "embeddings_only is mutually exclusive with return_embeddings "
                "and embds_layers_to_return"
            )

        batch_size, seq_len = tokens.size()

        expected_query_shape = (batch_size, seq_len + 1)
        if modalities.ndim != 2 or tuple(modalities.shape) != expected_query_shape:
            raise ValueError(
                "modalities must contain one target-modality row beyond the token inputs: "
                f"observed shape {tuple(modalities.shape)}, expected {expected_query_shape}."
            )
        if time_expanded.ndim != 3 or tuple(time_expanded.shape[:2]) != expected_query_shape:
            raise ValueError(
                "time_expanded must contain one target-time row beyond the token inputs: "
                f"observed leading shape {tuple(time_expanded.shape[:2])}, "
                f"expected {expected_query_shape}."
            )

        if mask is not None and mask.ndim == 3:
            # Insert the head axis so a [B, T, T] mask broadcasts across heads.
            mask = mask.unsqueeze(1)

        # print them

        # original_print(f"[rank {rank}] iteration {it} Forward pass with tokens shape: {tokens.shape} ")

        if self.config.use_dedicated_sink_token:
            tokens, continuous_tokens, modalities, time_expanded, mask = self._prepend_sink_inputs(
                tokens, continuous_tokens, modalities, time_expanded, mask
            )
            seq_len = tokens.shape[1]

        if self.config.use_learned_token_embds:
            embeddings = self.embeddings(tokens)
        else:
            embeddings = torch.zeros((batch_size, seq_len, self.embed_dim), device=tokens.device)

        if self.config.use_yoads_encoding_for_tokens:
            embeddings = embeddings + self._build_continuous_value_embedding(
                continuous_tokens, modalities, seq_len
            )

        if self.config.reg_positional_encodings:
            self.positional_encoding = self.positional_encoding.to(tokens.device)
            embeddings = embeddings + self.positional_encoding[:seq_len]

        if self.temporal_positional_encodings:
            temporal_positional_encodings = self.temporal_positional_encoding(time_expanded[:, :seq_len])
            temporal_positional_encodings = temporal_positional_encodings.to(tokens.device)
            embeddings = torch.cat([embeddings, temporal_positional_encodings], dim=-1)

        if self.add_age_gender_as_pe:
            embeddings = embeddings + self._build_demographic_embedding(
                tokens, modalities, time_expanded, seq_len, embeddings
            )

        modality_context, modality_embeddings = self._build_modality_embeddings(
            modalities, seq_len, embeddings.dtype
        )
        embeddings = embeddings + modality_context

        time_context, time_embeddings = self._build_time_embeddings(
            time_expanded, seq_len, embeddings.dtype
        )
        embeddings = embeddings + time_context

        next_modality_embeddings = modality_embeddings[:, 1:]
        next_time_embeddings = time_embeddings[:, 1:]

        # the idea is that since tokens are not uniform in time and each token comes from a different modality
        # we at least need to tell the model when will be the next token (time), and from which modality it will come
        # reminder - each modality has a range in the vocab size that it is assigned to
        # such that each modality has a range of possible values in the vocabulary
        # original_print(f"[rank {rank}] iteration {it} got embeddings, into transformer blocks")

        logits = self.transformer_encoder(embeddings, next_modality_embeddings, next_time_embeddings, time_expanded,
                                          ret_embds=return_embeddings,
                                          embds_layers_to_return=embds_layers_to_return,
                                          mask=mask,
                                          eval_=eval_, embeddings_only=embeddings_only)

        return logits

    def calculate_loss(self, logits, continuous_tokens, targets, modalities, i_step, int_mods=None,
                       mode='Train', cut_offs=None):

        if int_mods is None:
            interesting_names = [
                "_BloodTestsLoader",
                "_ItamarSleepLoader",
                "_BodyMeasuresLoader",
                "_ECGTextLoader",
                "_ABILoader",
                "_RetinaScanLoader",
                "_UltrasoundLoader",
                "_DEXALoader",
            ]
            # interesting modality numbers
            interesting_modality_numbers = []
            for name, number in self.modality_name_to_number.items():
                if any([substr in name for substr in interesting_names]):
                    interesting_modality_numbers.append(number)
        else:
            interesting_modality_numbers = int_mods

        # print all shapes of method input parameters in a pretty way
        # original_print("\n\n\nPrinting shapes of method input parameters:", flush=True)
        # original_print(f"_______________ MODE: {mode} _____________", flush=True)
        # original_print(f"{fabric.global_rank}: logits shape:            {logits.shape}", flush=True)
        # original_print(f"{fabric.global_rank}: continuous_tokens shape: {continuous_tokens.shape}", flush=True)
        # original_print(f"{fabric.global_rank}: targets shape:           {targets.shape}", flush=True)
        # original_print(f"{fabric.global_rank}: modalities shape:        {modalities.shape}\n\n", flush=True)

        # reduce number of samples to half
        if mode == 'Validation':
            print(f"prev shapes: {logits.shape}, {continuous_tokens.shape}, {targets.shape}, {modalities.shape}")

            small_sample = 10

            logits = logits[:small_sample]
            continuous_tokens = continuous_tokens[:small_sample]
            targets = targets[:small_sample]
            modalities = modalities[:small_sample]

            print(f"new shapes: {logits.shape}, {continuous_tokens.shape}, {targets.shape}, {modalities.shape}")

        if mode == 'Validation':
            print("We are in calc loss for validation")

        losses = {}
        use_soft_labels = bool(self.config.soft_labels)

        def zero_valid_target_result():
            zero_loss = logits.float().sum() * 0.0
            empty_corr = defaultdict(lambda: ([], []))
            return zero_loss, {}, {}, {}, {}, {}, empty_corr

        loss = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction='none',
            label_smoothing=getattr(self.config, 'label_smoothing', 0.0))
        if mode == 'Validation':
            print("loss shape: ", loss.shape)
        # make loss 0 at indecies where modality is self.mask_modality_val
        # if they are not the same shape then - and if modalities has 2 dims
        if len(modalities.shape) == 2 and logits.shape[1] != modalities.shape[1]:
            mods = modalities[:, 1:].contiguous().view(-1)
            modalities = modalities[:, 1:].contiguous()
            continuous_tokens = continuous_tokens[:, 1:].contiguous()
        else:
            mods = modalities.reshape(-1)
            continuous_tokens = continuous_tokens.reshape(modalities.shape)

        eligible_targets = prediction_target_mask(
            mods, self.modality_name_to_number, self.mask_modality_val, self.config, tokens=targets.reshape(-1))
        mask = ~eligible_targets
        exclude_context = bool(getattr(self.config, 'context_only_modalities', ()) or getattr(self.config,'context_only_token_ids',()))

        if cut_offs is not None:
            # Remove predictions before the cutoff and keep only tokens
            # whose modality names contain one of the interesting substrings.
            B = modalities.size(0)
            L = targets.size(1)

            # Create a positions tensor for the target positions: 1, 2, …, L
            pos = torch.arange(0, L, device=modalities.device).unsqueeze(0).expand(B, L)
            # Convert cut_offs (a list of cutoffs, one per batch) to a tensor of shape [B, 1]
            cutoffs = torch.tensor(cut_offs, device=modalities.device).unsqueeze(1)
            # Build a mask: True where the position is at least the cutoff
            mask_cutoff = pos >= cutoffs  # shape [B, L]

            # Build a mask for “interesting” tokens using modalities corresponding to the target positions
            # (i.e. modalities[:, :L])
            interesting_mask = torch.zeros((B, L), dtype=torch.bool, device=modalities.device)
            for modality_number in interesting_modality_numbers:
                interesting_mask = interesting_mask | (modalities[:, :L] == modality_number)

            # Hard labels use only valid requested targets. The soft-label path
            # retains its existing fallback behavior.
            final_mask = mask_cutoff & interesting_mask  # shape [B, L]
            if not use_soft_labels:
                final_mask = final_mask & (modalities[:, :L] != self.mask_modality_val)
                if not final_mask.any():
                    return zero_valid_target_result()
            elif final_mask.sum() == 0:
                print("No interesting tokens after cutoff, falling back to all tokens past mask")
                final_mask = mask_cutoff
                if final_mask.sum() == 0:
                    print("No tokens after cutoff, still.... doing all true")
                    final_mask = torch.ones_like(final_mask, dtype=torch.bool)

            if exclude_context:
                final_mask = final_mask & eligible_targets.view(B, L)
                if not final_mask.any():
                    return zero_valid_target_result()
            selected_modalities = modalities[:, :L][final_mask]
            if use_soft_labels and not (selected_modalities != self.mask_modality_val).any():
                return zero_valid_target_result()

            # Reshape the loss (computed with reduction='none') to [B, L].
            loss = loss.view(B, L)
            if use_soft_labels and not exclude_context:
                loss = (loss * final_mask.float()).mean()
            else:
                loss = loss[final_mask].mean()

            # Now update the tensors:
            # logits and targets already have shape [B, L, ...] and [B, L] respectively.
            logits = logits.view(B, L, -1)[final_mask]
            targets = targets.view(B, L)[final_mask]

            # For modalities and continuous_tokens, which originally have length L_full,
            # use only the first L tokens (i.e. corresponding to the targets)
            modalities = selected_modalities
            continuous_tokens = continuous_tokens[:, :L][final_mask]

        else:
            if use_soft_labels and not exclude_context:
                if not (~mask).any():
                    return zero_valid_target_result()
                loss[mask] = 0
                loss = loss.mean()
            else:
                valid_target_mask = ~mask
                if not valid_target_mask.any():
                    return zero_valid_target_result()
                loss = loss[valid_target_mask].mean()

            logits = logits.view(-1, logits.shape[-1])
            targets = targets.view(-1)
            modalities = modalities.view(-1)
            continuous_tokens = continuous_tokens.view(-1)
            if exclude_context:
                # Auxiliary losses and metrics must use the same eligible targets.
                logits = logits[eligible_targets]
                targets = targets[eligible_targets]
                modalities = modalities[eligible_targets]
                continuous_tokens = continuous_tokens[eligible_targets]

        if mode == 'Validation':
            print("loss shape after mask: ", loss.shape)

        if i_step % 50 == 0 or mode == 'Validation':
            log_metrics({f"Regular CE Loss {mode}": loss.item()})

        per_modality_loss = {}
        if i_step % 20 == 0 or mode == 'Validation':
            # calc loss per modality, and log in local metrics using te name of the modality (translating the number to the name)
            modality_name_to_number = self.modality_name_to_number
            for modality_name, modality_number in modality_name_to_number.items():
                # create mask for the modality - based on the modality number

                mask = (modalities == modality_number)

                masked_targets = targets[mask]

                # --- Validation checks ---
                shape_mismatch = (mask.shape != logits.shape[:-1])
                mask_empty = (masked_targets.numel() == 0)
                targets_out_of_range = (
                        masked_targets.numel() > 0 and
                        masked_targets.max() >= logits.size(-1)
                )

                is_bad = shape_mismatch or targets_out_of_range

                # --- Loss computation ---
                if is_bad:
                    modality_loss = torch.tensor(1234.0, device=logits.device, requires_grad=True)
                    print(f"Invalid per-modality loss inputs for {modality_name}; using the existing sentinel value.")
                elif mask_empty:
                    modality_loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
                else:
                    modality_loss = F.cross_entropy(
                        logits[mask],
                        masked_targets,
                        reduction='mean'
                    )

                # log_metrics({f"Per Modality Loss {mode} / {modality_name} Loss": modality_loss.item()})
                per_modality_loss[modality_name] = modality_loss

        if mode != 'Validation' or True:
            if self.config.soft_labels:
                loss = self.apply_soft_cross_entropy(logits, loss, losses, modalities, targets)

            if self.config.regularize_initial_embds_with_gaussians:
                loss = self.apply_add_ranking_embd_bins_reg_loss(loss, losses)

        if self.config.add_extra_loss_for_top_logits_from_other_modalities:
            loss = self.handle_next_mod_metrics(logits, loss, losses, modalities, mode, targets, i_step)

        if self.config.add_mae_loss_on_continuous_metrics:
            loss = self.handle_continuous_loss(logits, loss, losses, continuous_tokens, modalities, mode, targets,
                                               i_step,
                                               cut_offs, int_mods)

        # ---------------------- NEW: EMD Logic -----------------------
        if self.config.add_emd_loss == 'reg':
            loss = self.handle_EMD_loss(continuous_tokens, logits, loss, losses, modalities, targets)
        elif self.config.add_emd_loss == 'by_bins':
            loss = self.handle_EMD_loss_by_bin_size(continuous_tokens, logits, loss, losses, modalities, targets)
        elif self.config.add_emd_loss == 'none':
            pass
        else:
            raise ValueError(f"Unknown EMD loss type: {self.config.add_emd_loss}")
        # -------------------- End EMD logic ---------------------------

        # if i_step is divisble by 100
        if i_step % self.config.log_metric_every_k == 0:
            acc = self.calc_accs_from_loss(i_step, logits, modalities, mode, targets)

            # -------------------- 3) MSE / MAE / corr for continuous modalities --------------------
            corr_collector, mae_dict, mse_dict = self.calc_mae_mse_corr(continuous_tokens, logits, modalities, targets)
        else:
            # empty default varaibles
            acc = {}
            corr_collector = defaultdict(lambda: ([], []))
            mae_dict = {}
            mse_dict = {}
        return loss, per_modality_loss, acc, losses, mse_dict, mae_dict, corr_collector

    def calc_mae_mse_corr(self, continuous_tokens, logits, modalities, targets):
        mse_dict = {}
        mae_dict = {}
        # We first flatten or shape [B*T, vocab_size], etc., to gather everything easily
        T, V = logits.shape
        logits_2d = logits  # .view(-1, V)  # shape [B*T, vocab_size]
        targets_2d = targets  # .view(-1)  # shape [B*T]
        cont_2d = continuous_tokens.contiguous()  # .view(-1)  # shape [B*T],
        # We also collect predicted vs. ground‐truth for correlation
        corr_collector = defaultdict(lambda: ([], []))
        #   if continuous_tokens is aligned with tokens
        # modalities for each target position
        mods_for_targets_1d = modalities.contiguous()  # .view(-1)
        # We'll loop over each continuous modality:
        #   (a) gather the mask
        #   (b) do stable softmax for just that modality's bin columns
        #   (c) compute weighted average
        #   (d) compare to cont_2d => accumulate MSE/MAE
        for mod_name, mod_num in self.modality_name_to_number.items():
            # Check if this is a continuous modality by seeing if it's in self.mod2bininfo
            if mod_name not in self.mod2bininfo:
                # It's presumably categorical -> skip
                continue
            # e.g. self.mod2bininfo[mod_name] = (token_indices, bin_midpoints)
            token_indices, bin_midpoints = self.mod2bininfo[mod_name]
            # If for some reason length mismatch or empty, skip
            if len(token_indices) == 0:
                continue

            # mask for this mod
            mask_mod = (mods_for_targets_1d == mod_num)
            count_mod = mask_mod.sum().item()
            if count_mod == 0:
                # no tokens from this mod in the batch
                continue

            # Extract sub-arrays
            sub_logits = logits_2d[mask_mod]  # shape [K, vocab_size]
            sub_cont_gt = cont_2d[mask_mod]  # shape [K]

            with torch.no_grad():
                probs_bins = _stable_softmax_over_token_ids(sub_logits, token_indices)
            bin_midpoints_t = torch.as_tensor(bin_midpoints, dtype=probs_bins.dtype,
                                              device=probs_bins.device)  # shape [#bins]

            # shape [K]
            # check shapes fit, if not skip
            if probs_bins.shape[1] != len(bin_midpoints_t):
                continue

            weighted_preds = torch.matmul(probs_bins, bin_midpoints_t)

            # (d) Compare with sub_cont_gt => partial MSE/MAE
            diff = (weighted_preds - sub_cont_gt)
            se = diff.pow(2).sum()  # sum of squared errors
            ae = diff.abs().sum()  # sum of absolute errors

            mse_dict[mod_name] = (se, count_mod)
            mae_dict[mod_name] = (ae, count_mod)

            # also store values for correlation
            #   move them to CPU or numpy if you prefer
            corr_collector[mod_name][0].append(weighted_preds.detach().cpu())
            corr_collector[mod_name][1].append(sub_cont_gt.detach().cpu())
        return corr_collector, mae_dict, mse_dict

    def calc_accs_from_loss(self, i_step, logits, modalities, mode, targets):
        acc = {}
        if mode == 'Train' or mode == 'Validation':
            mods = modalities.contiguous()
            valid_mask = mods != self.mask_modality_val
            correct = logits.argmax(dim=-1) == targets
            accuracy = correct[valid_mask].float().sum()
            acc['Overall'] = accuracy, valid_mask.sum()
            if i_step % self.config.log_metric_every_k == 0 or mode == 'Validation':
                for modality_name, modality_number in self.modality_name_to_number.items():
                    mask = mods == modality_number
                    accuracy = (correct.float() * mask).sum()
                    acc[modality_name] = accuracy, mask.sum()
        return acc

    def handle_next_mod_metrics(self, logits, loss, losses, modalities, mode, targets, i_step):
        num_classes = logits.size(-1)
        token_ids_by_modality = {}
        for modality_name, vals in self.vals_per_modality.items():
            modality = self.modality_name_to_number[modality_name]
            absolute_ids = [int(val) + self.cum_base_value_per_modality[modality] for val in vals]
            vals_tensor = torch.as_tensor(absolute_ids, dtype=torch.long, device=logits.device)
            if vals_tensor.numel() == 0:
                continue
            token_ids_by_modality[modality] = vals_tensor

        logits_flat = logits.view(-1, num_classes)
        targets_flat = targets.view(-1)
        target_modalities_all = modalities.contiguous().view(-1)
        valid_mask = target_modalities_all != self.mask_modality_val
        target_declared_for_modality = torch.zeros_like(valid_mask)
        for modality, token_ids in token_ids_by_modality.items():
            modality_mask = target_modalities_all == modality
            if modality_mask.any():
                target_declared_for_modality[modality_mask] = torch.isin(
                    targets_flat[modality_mask], token_ids
                )
        valid_mask &= target_declared_for_modality
        if not valid_mask.any():
            return loss

        valid_logits = logits_flat[valid_mask]
        target_modalities = target_modalities_all[valid_mask]
        log_normalizer = torch.logsumexp(valid_logits, dim=-1)
        modality_penalties = []
        for modality, token_ids in token_ids_by_modality.items():
            modality_mask = target_modalities == modality
            if modality_mask.any():
                log_probability_mass = (
                    torch.logsumexp(valid_logits[modality_mask].index_select(-1, token_ids), dim=-1)
                    - log_normalizer[modality_mask]
                )
                modality_penalties.append(-log_probability_mass)

        if not modality_penalties:
            return loss

        extra_loss = torch.cat(modality_penalties).mean()
        extra_loss = extra_loss * self.config.scaling_factor_extra_loss_for_top_logits_from_other_modalities
        loss = loss + extra_loss
        losses['Extra Loss for Top Logits from Other Modalities'] = extra_loss

        top_logits_indices = valid_logits.argmax(dim=-1)
        modality_correct = torch.zeros_like(target_modalities, dtype=torch.bool)
        for modality, token_ids in token_ids_by_modality.items():
            modality_mask = target_modalities == modality
            if modality_mask.any():
                modality_correct[modality_mask] = torch.isin(
                    top_logits_indices[modality_mask], token_ids
                )
        modality_acc = modality_correct.float().mean()
        modality_not_acc = (~modality_correct).float().mean()

        if i_step % 50 == 0:
            log_metrics({f"Modality Accuracy {mode}": modality_acc.item()})
            log_metrics({f"Modality Not Accuracy {mode}": modality_not_acc.item()})
        mistakes_per_modality = {}
        for modality_name, modality_number in self.modality_name_to_number.items():
            mod_mask = target_modalities == modality_number
            modality_mistakes = (~modality_correct) & mod_mask
            mistakes_per_modality[modality_name] = modality_mistakes.sum().item()
        mistakes_per_modality = {k: v for k, v in
                                 sorted(mistakes_per_modality.items(), key=lambda item: item[1], reverse=True)}
        if i_step % 20 == 0:
            for modality_name, mistakes in mistakes_per_modality.items():
                log_metrics({f"Mistakes per Modality {mode} / {modality_name}": mistakes})
        return loss

    def apply_add_ranking_embd_bins_reg_loss(self, loss, losses):
        sigma = self.config.sigma_reg_gaussian_loss
        reg_losses = []
        for modality_name, vals in self.vals_per_modality.items():
            modality_number = self.modality_name_to_number[modality_name]
            modality_offset = self.cum_base_value_per_modality[modality_number]
            vals = [int(val) + modality_offset for val in vals]
            if len(vals) < 3 or modality_name in self.cat_cols:
                continue

            # Get embeddings for the modality
            modality_emb = self.embeddings.weight[vals]  # Shape [num_vals, embedding_dim]

            # Normalize embeddings
            modality_emb_norm = modality_emb / modality_emb.norm(dim=1, keepdim=True)

            # Compute cosine similarities
            cosines = modality_emb_norm @ modality_emb_norm.t()  # Shape [num_vals, num_vals]

            # Generate Gaussian weights
            indices = torch.arange(len(vals), device=modality_emb.device).unsqueeze(1)
            gaussian_weights = torch.exp(-0.5 * ((indices - indices.t()).float() / sigma) ** 2)
            gaussian_weights = gaussian_weights / gaussian_weights.sum(dim=1, keepdim=True)

            # Compute soft cross-entropy loss
            soft_ce = - (gaussian_weights * F.log_softmax(cosines, dim=1)).sum(dim=1).mean()
            reg_losses.append(soft_ce)
        if reg_losses:
            reg_gaussian_loss = torch.stack(reg_losses).mean()
            scaling_factor = self.config.scaling_factor_reg_gaussian_loss
            reg_gaussian_loss = scaling_factor * reg_gaussian_loss
            loss = loss + reg_gaussian_loss

            losses['Reg Gaussian Loss'] = reg_gaussian_loss
        return loss

    def apply_soft_cross_entropy(self, logits, loss, losses, modalities, targets):
        num_classes = logits.size(-1)  # Total number of classes in logits
        logits_flat = logits.view(-1, num_classes)
        targets_flat = targets.view(-1)
        valid_mask = modalities.contiguous().view(-1) != self.mask_modality_val
        # mask out part o fthe loss that
        valid_targets = targets_flat[valid_mask]
        valid_mods = modalities.contiguous().view(-1)[valid_mask]
        # Prepare modality-specific parameters
        modality_params = {}
        for modality_name, set_of_vals_per_mod in self.vals_per_modality.items():
            # if modality name in self.cat_cols we will not use soft labels - so lets set the sigma to 0
            sigma = self.config.SL_sigma
            if modality_name in self.cat_cols:
                sigma = 0.001
            modality = self.modality_name_to_number[modality_name]
            set_of_vals_per_mod = [i + self.cum_base_value_per_modality[modality] for i in set_of_vals_per_mod]
            mod_min, mod_max = min(set_of_vals_per_mod), max(set_of_vals_per_mod)
            modality_params[modality] = {
                'min_val': mod_min - 1,
                'max_val': mod_max + 1,
                'sigma': sigma  # Adjust if sigma varies per modality
            }
        # Create tensors for min_val, max_val, and sigma per sample
        modality_min = torch.zeros_like(valid_targets, dtype=torch.float)
        modality_max = torch.full_like(valid_targets, num_classes - 1, dtype=torch.float)
        modality_sigma = torch.full_like(valid_targets, self.config.SL_sigma, dtype=torch.float)
        for modality, params in modality_params.items():
            mod_mask = valid_mods == modality
            modality_min[mod_mask] = params['min_val']
            modality_max[mod_mask] = params['max_val']
            modality_sigma[mod_mask] = params['sigma']
        # Compute Gaussian soft labels in a vectorized manner
        ranges = torch.arange(0, num_classes, device=valid_targets.device).float()  # Shape [num_classes]
        targets_expanded = valid_targets.unsqueeze(1).float()  # Shape [num_valid_samples, 1]
        # Compute Gaussian distributions
        gaussian_vals = torch.exp(-0.5 * ((ranges - targets_expanded) / modality_sigma.unsqueeze(1)) ** 2)
        # Apply modality-specific min and max masks
        min_mask = ranges >= modality_min.unsqueeze(1)
        max_mask = ranges <= modality_max.unsqueeze(1)
        range_mask = min_mask & max_mask
        gaussian_vals = gaussian_vals * range_mask.float()
        # Normalize soft labels
        gaussian_sums = gaussian_vals.sum(dim=1, keepdim=True)
        # Avoid division by zero
        gaussian_sums = gaussian_sums + (gaussian_sums == 0).float()
        gaussian_vals = gaussian_vals / (gaussian_sums + 1e-12)
        # print how many value in the gaussian_vals are between 0 and 1 (not including 0 and 1)
        # print(
        #         f"Number of values in gaussian_vals between 0 and 1: {(gaussian_vals > 0).float().sum().item() - (gaussian_vals == 1).float().sum().item()}")
        # check that new gaussian targets are different from the original targets
        # print how many values are different
        # print(
        #         f"Number of values in gaussian_vals that are different from the original targets: {(gaussian_vals != targets_expanded).float().sum().item()}")
        # Compute the loss
        log_probs = F.log_softmax(logits_flat[valid_mask], dim=1)
        soft_cross_entropy = -(gaussian_vals * log_probs)
        if self.config.take_loss_only_on_mod_vocab:
            # create a mask for the valid targets that are in the modality vocab
            # and multiply this mask by the soft cross entropy
            valid_targets_in_mod_vocab = gaussian_vals != 0
            soft_cross_entropy = soft_cross_entropy * valid_targets_in_mod_vocab

        soft_cross_entropy = soft_cross_entropy.sum(dim=1)

        soft_cross_entropy = soft_cross_entropy.mean()

        loss = soft_cross_entropy * self.config.soft_labels_scale
        losses['Soft Cross Entropy'] = soft_cross_entropy
        return loss

    def handle_continuous_loss(
            self,
            logits: torch.Tensor,
            loss: torch.Tensor,
            losses: dict,
            continuous_tokens: torch.Tensor,
            modalities: torch.Tensor,
            mode: str,
            targets: torch.Tensor,
            i_step: int,
            cut_offs=None,
            mods=None,
    ) -> torch.Tensor:
        """
        Adds a Z‑score MAE loss over continuous modalities and, if no cutoffs were applied,
        also a temporal consistency loss.

        For each continuous modality (one that has bin info):
          1) Select positions matching that modality.
          2) Restrict logits to valid bins, compute a stable softmax, and calculate the expected
             continuous value.
          3) Z‑score both the expected value and the ground-truth.
          4) Compute the MAE in the standardized space.
          5) Average these losses and scale by `self.config.mae_loss_scale`, then add to the main loss.


        Args:
            logits (Tensor): shape [N, vocab_size] (flattened from [B, T, vocab_size]).
            loss (Tensor): current scalar loss (e.g. cross-entropy).
            losses (dict): dictionary for tracking loss components.
            continuous_tokens (Tensor): shape [N] (flattened from [B, T]) of real values.
            modalities (Tensor): shape [N] (flattened from [B, T]) of modality IDs.
            mode (str): e.g. "Train" or "Validation".
            targets (Tensor): original targets used to recover batch/sequence dimensions.
            i_step (int): current training iteration.
            cut_offs (Optional[Any]): if not None, cutoffs were applied (and temporal consistency is skipped).

        Returns:
            Tensor: Updated loss with added continuous and (if applicable) temporal consistency penalties.
        """

        # Assume inputs are flattened: logits: [N, vocab_size], continuous_tokens: [N], modalities: [N]
        T, V = logits.shape
        logits_2d = logits
        cont_2d = continuous_tokens.contiguous()
        mods_1d = modalities.contiguous()

        all_mae_terms = []

        for mod_name, mod_num in self.modality_name_to_number.items():
            # Process only modalities with bin info.
            if mod_name not in self.mod2bininfo:
                continue
            token_indices, bin_midpoints = self.mod2bininfo[mod_name]
            if len(token_indices) == 0:
                continue
            if mod_name not in self.mod2stats:
                continue

            mod_mean = self.mod2stats[mod_name].get("mean", 0.0)
            mod_std = self.mod2stats[mod_name].get("std", 1.0)
            eps = 1e-8
            effective_std = max(mod_std, eps)

            # Gather positions for this modality.
            mask_mod = (mods_1d == mod_num)
            if not mask_mod.any():
                continue

            sub_logits = logits_2d[mask_mod]  # shape: [K, vocab_size]
            sub_cont_gt = cont_2d[mask_mod]  # shape: [K]

            probs_bins = _stable_softmax_over_token_ids(sub_logits, token_indices)
            if probs_bins.shape[1] != len(bin_midpoints):
                continue

            bin_midpoints_t = torch.as_tensor(bin_midpoints, device=probs_bins.device, dtype=probs_bins.dtype)
            pred_real = probs_bins @ bin_midpoints_t

            # Z‑score transform.
            zscore_pred = (pred_real - mod_mean) / effective_std
            zscore_true = (sub_cont_gt - mod_mean) / effective_std

            mae_mod = torch.mean(torch.abs(zscore_pred - zscore_true))

            all_mae_terms.append(mae_mod)

        if len(all_mae_terms) > 0:
            mae_all = torch.stack(all_mae_terms).mean()
            scale = self.config.mae_loss_scale
            mae_scaled = mae_all * scale
            loss = loss + mae_scaled
            losses[f"ZscoreMAE_{mode}"] = mae_all
            losses[f"ZscoreMAE_scaled_{mode}"] = mae_scaled

        return loss

    def handle_EMD_loss(self, continuous_tokens, logits, loss, losses, modalities, targets):
        """
        Compute an Earth Mover's Distance (EMD) term across continuous modalities and
        add it to the main loss. The user has EMD turned on via self.config.add_emd_loss,
        and controls the scale via self.config.emd_loss_scale.

        Args:
            continuous_tokens (Tensor): shape [B, T], real (continuous) values for each token.
            logits (Tensor): shape [B, T, vocab_size], next-token logits from the model.
            loss (Tensor): incoming scalar loss (e.g. cross-entropy).
            losses (dict): dictionary for collecting intermediate loss components.
            modalities (Tensor): shape [B, T], integer modality IDs.
            targets (Tensor): shape [B, T], the discrete token targets for next-token prediction.

        Returns:
            Tensor: updated loss with the scaled EMD term added.
        """
        # We'll accumulate an EMD across all *continuous* modalities
        emd_accum = 0.0
        emd_count = 0

        T, V = logits.shape

        # Make logits contiguous before reshaping
        logits_2d = logits.contiguous()  # .view(-1, V)  # shape: [B*T, vocab_size]

        # Also make the slices contiguous before view(...)
        cont_2d = continuous_tokens.contiguous()  # .view(-1)  # shape: [B*T]
        mods_2d = modalities.contiguous()  # .view(-1)  # shape: [B*T]

        for mod_name, mod_num in self.modality_name_to_number.items():
            # Only do EMD if we have bins for this continuous modality
            if mod_name not in self.mod2bininfo:
                continue

            token_indices, bin_midpoints = self.mod2bininfo[mod_name]
            if len(token_indices) == 0:
                # No valid bin indices => skip
                continue

            # Mask for positions with this modality
            mask_mod = (mods_2d == mod_num)
            count_mod = mask_mod.sum().item()
            if count_mod == 0:
                continue

            # Slice out the relevant logits
            sub_logits = logits_2d[mask_mod]  # shape [K, vocab_size]

            pred_probs_bins = _stable_softmax_over_token_ids(sub_logits, token_indices)

            # Build "true" distribution. We assume 1-hot from actual target tokens,
            # but you could also incorporate soft-label logic if desired.
            sub_targets = targets.contiguous().view(-1)[mask_mod]  # shape [K]

            # Convert token -> bin index
            bin_id_for_token = {}
            for i_bin, tok_id in enumerate(token_indices):
                bin_id_for_token[int(tok_id)] = i_bin

            K = len(sub_targets)
            true_probs_bins = torch.zeros(K, len(token_indices), device=sub_logits.device)
            for i_row in range(K):
                t_i = int(sub_targets[i_row].item())
                if t_i in bin_id_for_token:
                    idx_bin = bin_id_for_token[t_i]
                    true_probs_bins[i_row, idx_bin] = 1.0
                # else: mismatch/padded => effectively a zero distribution

            # Compute EMD between pred_probs_bins and true_probs_bins
            emd_here = self.emd_loss_1d(pred_probs_bins, true_probs_bins)
            emd_accum = emd_accum + (emd_here * K)
            emd_count += K

        # Aggregate the EMD and scale it
        if emd_count > 0:
            average_emd = emd_accum / emd_count
            scaled_emd = self.config.emd_loss_scale * average_emd
            loss = loss + scaled_emd

            # For logging
            losses['EMD'] = average_emd.detach()
            losses['EMD_scaled'] = scaled_emd.detach()

        return loss

    def emd_loss_1d(self, pred_probs: torch.Tensor,  # shape [K, #bins]
                    true_probs: torch.Tensor,  # shape [K, #bins]
                    ) -> torch.Tensor:
        """
        Compute the 1D Earth Mover's Distance (Wasserstein-1) between
        two discrete distributions pred_probs and true_probs, each shaped [K, #bins].

        EMD in 1D is the sum over bins of the absolute difference of the CDFs.
        i.e. EMD = \sum_j |CDF_pred(j) - CDF_true(j)|.

        Returns: scalar tensor with mean EMD over the K samples.
        """
        # CDF along each row
        cdf_pred = torch.cumsum(pred_probs, dim=1)  # shape [K, #bins]
        cdf_true = torch.cumsum(true_probs, dim=1)  # shape [K, #bins]

        # L1 distance between CDFs, then sum across bins
        emd_per_sample = torch.sum(torch.abs(cdf_pred - cdf_true), dim=1)
        emd_mean = emd_per_sample.mean()
        return emd_mean

    def handle_EMD_loss_by_bin_size(
            self,
            continuous_tokens: torch.Tensor,
            logits: torch.Tensor,
            loss: torch.Tensor,
            losses: dict,
            modalities: torch.Tensor,
            targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute an Earth Mover's Distance (EMD) penalty across continuous modalities,
        *accounting for actual bin edges*. The final EMD is averaged over all valid
        tokens and scaled by `self.config.emd_loss_scale`, then added to `loss`.

        **Additionally** we apply z‐score normalization to the bin edges, just like
        MAE uses z‐score. That way, large‐range modalities don't dominate purely by
        scale.

        Assumes:
          - continuous_tokens: shape [B, T], real values (e.g. mg/dL)
          - logits: shape [B, T, vocab_size], next-token logits
          - loss: scalar (existing main loss)
          - losses: dict for collecting sub-loss values
          - modalities: shape [B, T], integer IDs
          - targets: shape [B, T], discrete token IDs (one for each next token)
          - self.mod2stats: has "mean" and "std" for each continuous modality.

        Returns:
          Updated `loss` with EMD penalty added.
        """
        emd_accum = 0.0
        emd_count = 0

        T, V = logits.shape

        # Flatten for "next token" positions
        logits_2d = logits  # .view(-1, V)
        cont_2d = continuous_tokens.contiguous()  # .view(-1)
        mods_2d = modalities.contiguous()  # .view(-1)
        tgts_2d = targets  # .view(-1)

        # Helper that computes EMD with variable (z‐scored) bin edges
        def emd_1d_bin_edges(pred_probs, true_probs, bin_edges_z):
            """
            pred_probs: [K, n], predicted distribution
            true_probs: [K, n], ground-truth distribution
            bin_edges_z: shape [n+1], the *z‐scored* edges

            Returns: shape [K], EMD for each row
            """
            K, n = pred_probs.shape
            device = pred_probs.device

            # Build cdfs
            cdf_pred = torch.cat(
                [torch.zeros(K, 1, device=device),
                 torch.cumsum(pred_probs, dim=1)],
                dim=1
            )  # [K, n+1]

            cdf_true = torch.cat(
                [torch.zeros(K, 1, device=device),
                 torch.cumsum(true_probs, dim=1)],
                dim=1
            )  # [K, n+1]

            # Convert bin_edges to tensor
            be = bin_edges_z.to(device=device).float()  # shape [n+1]
            widths = be[1:] - be[:-1]  # shape [n]

            diff_cdf = torch.abs(cdf_pred[:, 1:] - cdf_true[:, 1:])  # [K, n]
            emd_per_row = torch.sum(diff_cdf * widths.unsqueeze(0), dim=1)  # [K]
            return emd_per_row

        # Loop over each continuous modality
        for mod_name, mod_num in self.modality_name_to_number.items():
            if mod_name not in self.mod2bininfo:
                continue
            token_indices, bin_midpoints = self.mod2bininfo[mod_name]
            if len(token_indices) == 0:
                continue

            # Also need real bin edges in self.bins[mod_name]
            if mod_name not in self.bins:
                continue
            raw_bin_edges = self.bins[mod_name]  # length n+1

            if len(token_indices) + 1 != len(raw_bin_edges):
                # print(f"Skipping {mod_name} because len(token_indices)={len(token_indices):3} and len(raw_bin_edges)"
                #       f"={len(raw_bin_edges)}")
                continue

            # We also need mean/std so we can standardize the edges
            if mod_name not in self.mod2stats:
                continue

            m_mean = self.mod2stats[mod_name].get("mean", 0.0)
            m_std = self.mod2stats[mod_name].get("std", 1.0)
            eps = 1e-8
            effective_std = max(m_std, eps)

            # transform bin_edges => zscore
            # e'_i = ( e_i - mean ) / std
            bin_edges_z = [(edge - m_mean) / effective_std for edge in raw_bin_edges]
            bin_edges_z = torch.tensor(bin_edges_z, dtype=torch.float32)

            # filter out positions for this modality
            mask_mod = (mods_2d == mod_num)
            if not mask_mod.any():
                continue

            sub_logits = logits_2d[mask_mod]  # shape [K, vocab_size]
            K = sub_logits.shape[0]
            pred_probs = _stable_softmax_over_token_ids(sub_logits, token_indices)

            # Build 1‐hot "true" distribution
            sub_targets = tgts_2d[mask_mod]  # [K]
            num_bins = len(token_indices)
            true_probs = torch.zeros(K, num_bins, device=sub_logits.device)

            bin_id_for_token = {}
            for i_bin, tok_id in enumerate(token_indices):
                bin_id_for_token[int(tok_id)] = i_bin

            for i_row in range(K):
                t_id = int(sub_targets[i_row].item())
                if t_id in bin_id_for_token:
                    idxb = bin_id_for_token[t_id]
                    true_probs[i_row, idxb] = 1.0

            # compute EMD using the *z‐scored* bin_edges
            emd_vals = emd_1d_bin_edges(pred_probs, true_probs, bin_edges_z)  # [K]
            emd_accum = emd_accum + emd_vals.sum()
            emd_count += K

        # Final
        if emd_count > 0:
            mean_emd = emd_accum / emd_count
            scaled_emd = self.config.emd_loss_scale * mean_emd
            loss = loss + scaled_emd

            # For logging
            losses['EMD'] = mean_emd.detach()
            losses['EMD_scaled'] = scaled_emd.detach()

        return loss

    def top_k_logits(self, logits, k):
        """Filter logits to keep only the top k."""
        if k == 0:
            return logits
        values, _ = torch.topk(logits, k)
        min_values = values[:, -1].unsqueeze(1).expand_as(logits)
        return torch.where(logits < min_values, torch.full_like(logits, float('-inf')), logits)

    def sample_from_logits(self, logits, k):
        """Sample an index from top k logits."""
        filtered_logits = self.top_k_logits(logits, k=k)
        probabilities = torch.nn.functional.softmax(filtered_logits, dim=-1)
        next_point = torch.multinomial(probabilities, 1)
        return next_point

    def configure_optimizers(self, weight_decay, learning_rate, device):
        """
        This function will configure the optimizer for the model. It will create two groups of parameters, one for
        the weight decay, and one for the no weight decay. It will then create an AdamW optimizer with the given
        learning rate and the two groups of parameters.
        :param weight_decay:
        :param learning_rate:
        :param device:
        :return:
        """
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        if True:
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and torch.cuda.is_available()
        print(f"using fused AdamW: {1 if use_fused else 0}")
        log_metrics({"fused AdamW": use_fused})
        if self.config.optimizer == 'adam':
            optimizer = torch.optim.Adam(params=optim_groups, lr=learning_rate, betas=(self.config.b1, self.config.b2),
                                         eps=1e-8,
                                         weight_decay=weight_decay)
        elif self.config.optimizer == 'adamw':
            optimizer = torch.optim.AdamW(params=optim_groups, lr=learning_rate, betas=(self.config.b1, self.config.b2),
                                          eps=1e-8,
                                          fused=use_fused)
        elif self.config.optimizer == 'adagrad':
            optimizer = torch.optim.Adagrad(params=optim_groups, lr=learning_rate, lr_decay=0,
                                            weight_decay=weight_decay,
                                            initial_accumulator_value=0, eps=1e-10)
        elif self.config.optimizer == 'rmsprop':
            optimizer = torch.optim.RMSprop(params=optim_groups, lr=learning_rate, alpha=0.99, eps=1e-8,
                                            weight_decay=weight_decay, momentum=0, centered=False)
        elif self.config.optimizer == 'sgd':
            optimizer = torch.optim.SGD(params=optim_groups, lr=learning_rate, momentum=0, dampening=0,
                                        weight_decay=weight_decay,
                                        nesterov=False)
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        return optimizer
