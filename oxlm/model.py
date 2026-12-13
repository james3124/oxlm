"""A decoder-only GPT written from scratch in PyTorch.

Deliberately small and readable (Phase 1 of PLAN.md):
  - learned positional embeddings (RoPE comes later, Phase 5)
  - pre-norm transformer blocks (LayerNorm -> attention -> residual, etc.)
  - causal mask enforced via scaled_dot_product_attention(is_causal=True)
  - weight tying between token embedding and LM head (saves params, helps small models)

DeepSeek-V3 techniques (Epoch AI summary, Jan 2025) behind config flags,
all default OFF so the vanilla baseline above stays the control run:
  - attn_type="gqa": grouped-query attention (fewer KV heads -> smaller KV cache)
  - attn_type="mla": multi-head latent attention (cache a low-rank KV latent;
    training-form implementation — see CausalSelfAttention note)
  - attn_type="ssa": SSA-style sparse attention — per query/head, dynamically
    select top-k completed KV blocks by content (mean-key block summaries)
    + local window + attention sinks. Educational 1-level indexer: block
    scoring is O(T^2/block) — true subquadratic routing needs a hierarchical
    tree indexer whose depth grows with T (ZHA, arXiv:2610.42112) and a
    block-sparse kernel; our block_size<=128 toy doesn't need either.
  - moe_experts>0: shared expert(s) + routed experts, aux-loss-free bias balancing
  - mtp_depth>0: multi-token prediction auxiliary heads (t+2, t+3, ...)

No HuggingFace models here. Every line is yours to debug.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128     # max context length (in tokens)
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    # --- DeepSeek-style options (defaults = vanilla baseline) ---
    attn_type: str = "mha"            # "mha" | "gqa" | "mla" | "ssa" | "dsa" | "hybrid" (3×KDA+1×MLA) | "hybrid_dsa" (3×KDA+1×DSA)
    n_kv_heads: int | None = None     # GQA; None -> n_head (plain MHA)
    kv_latent_dim: int | None = None  # MLA; None -> head_dim
    q_latent_dim: int | None = None   # MLA; None -> n_embd
    ssa_block_size: int = 16          # SSA: KV block size for selection
    ssa_topk_blocks: int = 2          # SSA: completed blocks selected per query/head
    ssa_local_window: int = 32        # SSA: always-attend recent tokens (incl. self)
    ssa_sinks: int = 4                # SSA: always-attend first tokens (attention sinks)
    # --- Phase 4 modern-architecture options (defaults = legacy Phase-1 model) ---
    norm_type: str = "layer"          # "layer" | "rms"
    pos_type: str = "learned"         # "learned" | "rope"
    rope_theta: float = 10000.0
    mlp_type: str = "gelu"            # "gelu" | "swiglu" | "situ" (Kimi K3 SiTU-GLU)
    mlp_hidden_dim: int | None = None # SwiGLU hidden; None -> 8/3 * n_embd rounded to /8
    situ_beta1: float = 4.0           # SiTU gate softcap (K3 value)
    situ_beta2: float = 25.0          # SiTU up-branch softcap (K3 value)
    # --- Kimi K3 architecture axes (all default off = legacy behavior) ---
    attn_residuals: bool = False      # AttnRes: block input = learnedNow attends over embedding+prev block outputs
    moe_latent_dim: int | None = None # Stable LatentMoE: shared down/up projection around experts
    moe_balance_mode: str = "bias"    # "bias" (DeepSeek aux-free) | "quantile" (K3 quantile balancing)
    # --- Qwen4-style extras ---
    ngram_vocab_size: int = 0         # >0: hashed bigram/trigram embedding table (entries), injected at layer 2
    dsa_index_heads: int = 4          # DSA lightning indexer query heads (MQA: shared key)
    dsa_index_dim: int = 32           # indexer head dim (lite; Qwen4/K3.1 use 128)
    dsa_topk_tokens: int = 64         # DSA selected tokens per query (Qwen4 budget 2048 at full scale)
    dsa_aux_weight: float = 0.01      # DSA indexer KL aux-loss weight
    qk_norm: bool = False             # RMSNorm on Q/K per head before RoPE (Qwen3/4 stability)
    mtp_depth: int = 0                # >0: extra blocks predict t+2, t+3, ...
    mtp_weight: float = 0.3           # loss weight on auxiliary MTP losses
    moe_experts: int = 0              # >0: routed experts replace the dense MLP
    moe_topk: int = 2
    moe_shared_experts: int = 1       # always-on shared experts (DeepSeekMoE)
    moe_expert_dim: int | None = None # None -> 2*n_embd
    moe_balance_gamma: float = 0.01   # aux-loss-free bias nudge per training step

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, "n_embd must divide evenly by n_head"
        assert self.attn_type in ("mha", "gqa", "mla", "ssa", "dsa", "hybrid", "hybrid_dsa"), self.attn_type
        assert self.ngram_vocab_size >= 0
        if self.ngram_vocab_size > 0:
            assert self.n_layer >= 2, "n-gram embeddings inject at layer 2 (need >=2 layers)"
            assert not self.attn_residuals, "n-gram injection + AttnRes combo not supported (v1)"
        assert self.dsa_index_heads > 0 and self.dsa_index_dim > 0 and self.dsa_topk_tokens > 0
        assert self.mlp_type in ("gelu", "swiglu", "situ"), self.mlp_type
        assert self.situ_beta1 > 0 and self.situ_beta2 > 0
        assert self.moe_balance_mode in ("bias", "quantile"), self.moe_balance_mode
        if self.moe_latent_dim is not None:
            assert self.moe_experts > 0 and self.moe_latent_dim > 0
        if self.attn_residuals:
            assert self.mtp_depth == 0, "AttnRes + MTP not supported (MTP blocks use plain residuals)"
        assert self.ssa_block_size > 0 and self.ssa_topk_blocks > 0
        assert self.ssa_local_window > 0 and self.ssa_sinks >= 0
        assert self.norm_type in ("layer", "rms"), self.norm_type
        assert self.pos_type in ("learned", "rope"), self.pos_type
        assert self.mlp_type in ("gelu", "swiglu", "situ"), self.mlp_type
        if self.pos_type == "rope":
            assert (self.n_embd // self.n_head) % 2 == 0, "RoPE needs even head_dim"
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_head
        assert self.n_head % self.n_kv_heads == 0, "n_head must divide by n_kv_heads"
        if self.attn_type in ("mla", "hybrid"):
            if self.kv_latent_dim is None:
                self.kv_latent_dim = self.n_embd // self.n_head
            if self.q_latent_dim is None:
                self.q_latent_dim = self.n_embd
            assert self.kv_latent_dim > 0 and self.q_latent_dim > 0
        assert self.mtp_depth >= 0
        if self.moe_experts > 0:
            assert 1 <= self.moe_topk <= self.moe_experts
            assert self.moe_shared_experts >= 0


class RMSNorm(nn.Module):
    """Root-mean-square normalization (no mean-centering, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _make_norm(cfg: GPTConfig):
    return RMSNorm(cfg.n_embd) if cfg.norm_type == "rms" else nn.LayerNorm(cfg.n_embd)


class KDAAttention(nn.Module):
    """Kimi Delta Attention (lite): gated delta-rule linear attention.

    Per-head recurrent state S (head_dim × head_dim), updated per token:
        S ← α_t · S                                  (learned decay gate)
        S ← S + β_t · k_t ⊗ (v_t − k_tᵀS)            (delta rule write)
        o_t = q_tᵀ S                                  (read, q scaled 1/√d)
    q/k are L2-normalized (delta-rule stability); output is sigmoid-gated.
    This is a sequential *reference* implementation (loop over T) for
    correctness at toy scale — production KDA uses chunkwise-parallel
    kernels (FlashKDA) and a short depthwise conv we omit here.
    Used for 3 of every 4 layers when attn_type="hybrid" (K3 pattern).
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        C = cfg.n_embd
        self.q_proj = nn.Linear(C, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(C, cfg.n_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(C, cfg.n_head * self.head_dim, bias=False)
        self.alpha_proj = nn.Linear(C, cfg.n_head, bias=True)   # decay gate
        self.beta_proj = nn.Linear(C, cfg.n_head, bias=True)    # write gate
        self.gate_proj = nn.Linear(C, cfg.n_head * self.head_dim, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, D), dim=-1) / (D ** 0.5)
        k = F.normalize(self.k_proj(x).view(B, T, H, D), dim=-1)
        v = self.v_proj(x).view(B, T, H, D)
        alpha = torch.sigmoid(self.alpha_proj(x))       # (B,T,H) decay < 1
        beta = torch.sigmoid(self.beta_proj(x))         # (B,T,H) write strength
        gate = torch.sigmoid(self.gate_proj(x).view(B, T, H, D))
        state = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            state = state * alpha[:, t].view(B, H, 1, 1)
            kt = k[:, t]                                # (B,H,D)
            err = v[:, t] - torch.einsum("bhd,bhde->bhe", kt, state)
            state = state + beta[:, t].view(B, H, 1, 1) * torch.einsum("bhd,bhe->bhde", kt, err)
            o_t = torch.einsum("bhd,bhde->bhe", q[:, t], state)
            outs.append(o_t * gate[:, t])
        y = torch.stack(outs, dim=1).reshape(B, T, C)   # (B,T,H*D) -> (B,T,C)
        return self.resid_dropout(self.proj(y))


def _make_attn(cfg: GPTConfig, layer_idx: int = 0):
    if cfg.attn_type in ("hybrid", "hybrid_dsa"):
        # K3 pattern: 3 KDA layers then 1 global layer, repeating; final layer global.
        # hybrid -> MLA quarters (K3.0), hybrid_dsa -> DSA quarters (K3.1/Qwen4-style).
        if layer_idx % 4 == 3 or layer_idx == cfg.n_layer - 1:
            return CausalSelfAttention(cfg)  # effective type mla/dsa (see its __init__)
        return KDAAttention(cfg)
    return CausalSelfAttention(cfg)


class CausalSelfAttention(nn.Module):
    """Attention with three interchangeable KV strategies:

    - "mha": every query head gets its own K/V head (baseline).
    - "gqa": `n_kv_heads` K/V heads shared by groups of query heads
      (standard KV-cache reduction; repeat_interleave expansion below).
    - "mla": DeepSeek multi-head latent attention, training form. K/V for
      all heads are generated from ONE cached low-rank latent tensor, so
      the cacheable state per token is `kv_latent_dim` floats instead of
      2*n_head*head_dim. Notes vs production MLA (DeepSeek-V2/V3):
      * Production inference absorbs the up-projections into Q/O and caches
        only latents; our generate() recomputes the full sequence (no KV
        cache yet), so forward() just uses compress->expand directly —
        mathematically the same function the absorbed form computes.
      * Production MLA needs decoupled RoPE because RoPE on keys does not
        commute with low-rank absorption. We use learned positional
        embeddings (added before this module), so the issue doesn't arise.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # Hybrid blocks instantiate this class only for their MLA/DSA quarter.
        self.attn_type = ("mla" if cfg.attn_type in ("mla", "hybrid")
                          else "dsa" if cfg.attn_type in ("dsa", "hybrid_dsa")
                          else cfg.attn_type)
        self.n_kv = cfg.n_head if self.attn_type == "mla" else cfg.n_kv_heads
        if self.attn_type == "mla":
            self.q_down = nn.Linear(cfg.n_embd, cfg.q_latent_dim, bias=False)
            self.q_up = nn.Linear(cfg.q_latent_dim, cfg.n_head * self.head_dim, bias=False)
            self.kv_down = nn.Linear(cfg.n_embd, cfg.kv_latent_dim, bias=False)
            self.k_up = nn.Linear(cfg.kv_latent_dim, cfg.n_head * self.head_dim, bias=False)
            self.v_up = nn.Linear(cfg.kv_latent_dim, cfg.n_head * self.head_dim, bias=False)
        else:
            self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
            self.kv_proj = nn.Linear(cfg.n_embd, 2 * self.n_kv * self.head_dim, bias=False)
        if self.attn_type == "dsa":
            # Lightning indexer (MQA): many query heads, one shared key head.
            self.dsa_index_heads = cfg.dsa_index_heads
            self.dsa_index_dim = cfg.dsa_index_dim
            self.index_q_proj = nn.Linear(cfg.n_embd, cfg.dsa_index_heads * cfg.dsa_index_dim, bias=False)
            self.index_k_proj = nn.Linear(cfg.n_embd, cfg.dsa_index_dim, bias=False)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.last_aux_loss = None
        self.ssa_block_size = cfg.ssa_block_size
        self.ssa_topk_blocks = cfg.ssa_topk_blocks
        self.ssa_local_window = cfg.ssa_local_window
        self.ssa_sinks = cfg.ssa_sinks
        self.pos_type = cfg.pos_type
        if cfg.pos_type == "rope":
            inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            t = torch.arange(cfg.block_size).float()
            freqs = torch.outer(t, inv_freq)  # (block_size, head_dim/2)
            self.register_buffer("rope_cos", freqs.cos(), persistent=False)
            self.register_buffer("rope_sin", freqs.sin(), persistent=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate pairs of x's last dim by position. x: (B,H,T,D)."""
        T = x.shape[2]
        cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(0)  # (1,1,T,D/2)
        sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(0)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)

    # MLA helpers (also used by tests to prove the cacheable state is small)
    def kv_latents(self, x: torch.Tensor):
        """(q_latent, kv_latent): everything needed to rebuild Q/K/V."""
        return self.q_down(x), self.kv_down(x)

    def expand_kv(self, kv_latent: torch.Tensor):
        """kv_latent (B,T,d_latent) -> K,V each (B,n_head,T,head_dim)."""
        B, T, _ = kv_latent.shape
        k = self.k_up(kv_latent).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_up(kv_latent).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        return k, v

    def _dsa_scores_and_mask(self, x: torch.Tensor):
        """Lightning-indexer scores (causal-masked) + top-k token mask.

        Indexer: multiple query heads share one key head (MQA); scores are
        averaged over index heads. Selection is shared across attention
        heads (DSA design), plus always-on local window + sinks (reusing
        the ssa_* config fields). Returns (masked_scores (B,T,T), mask (B,1,T,T)).
        """
        B, T, C = x.shape
        iq = self.index_q_proj(x).view(B, T, self.dsa_index_heads, self.dsa_index_dim)
        ik = self.index_k_proj(x)  # (B,T,Di) shared key
        scores = torch.einsum("bqhd,bkd->bqk", iq, ik) / (self.dsa_index_heads * (self.dsa_index_dim ** 0.5))
        positions = torch.arange(T, device=x.device)
        causal = positions[None, :] <= positions[:, None]
        masked = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        kk = min(self.cfg.dsa_topk_tokens, T)
        topv, topi = torch.topk(masked, k=kk, dim=-1)
        selected = ((positions[None, None, :] == topi.unsqueeze(-1))
                    & (topv.unsqueeze(-1) > float("-inf"))).any(dim=2)  # (B,Tq,Tk)
        local = causal & (positions[None, :] > positions[:, None] - self.ssa_local_window)
        sinks = causal & (positions[None, :] < self.ssa_sinks)
        allowed = (selected | local.unsqueeze(0) | sinks.unsqueeze(0)) & causal.unsqueeze(0)
        return masked, allowed.unsqueeze(1)

    def _dsa_allowed_mask(self, x: torch.Tensor) -> torch.Tensor:
        return self._dsa_scores_and_mask(x)[1]

    def _dsa_attention(self, x, q, k, v):
        masked_scores, mask = self._dsa_scores_and_mask(x)
        if self.training and torch.is_grad_enabled():
            # Indexer aux loss: KL(main-attention || indexer) over causal positions.
            main_scores = torch.einsum("bhtd,bhsd->bhts", q, k) / (q.size(-1) ** 0.5)
            T = q.shape[2]
            pos = torch.arange(T, device=q.device)
            causal = pos[None, :] <= pos[:, None]
            main_scores = main_scores.masked_fill(~causal[None, None], float("-inf"))
            main_probs = torch.softmax(main_scores.float(), dim=-1).detach().mean(dim=1)  # (B,T,T)
            idx_probs = torch.softmax(masked_scores.float(), dim=-1)
            kl = (main_probs * (torch.log(main_probs.clamp_min(1e-9))
                                - torch.log(idx_probs.clamp_min(1e-9)))).sum(dim=-1).mean()
            self.last_aux_loss = kl
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.attn_dropout.p if self.training else 0.0)
        return y

    def _ssa_allowed_mask(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Boolean (B,H,T,T) causal sparse mask for SSA-style selection.

        Per query/head: always attend to (a) the first `ssa_sinks` tokens and
        (b) the last `ssa_local_window` tokens up to self; additionally attend
        to every token in the top-`ssa_topk_blocks` *completed* KV blocks,
        scored by q . mean(keys in block). Completed = block end <= query pos,
        so block summaries never leak future keys (the current block is only
        reachable via the local window). Selection indices are non-differentiable
        (gradients flow through the selected tokens' K/V, as in block-sparse
        training); scoring all blocks costs O(T^2/block) — see module docstring.
        """
        B, H, T, D = q.shape
        bs = self.ssa_block_size
        n_blocks = (T + bs - 1) // bs
        device = q.device
        positions = torch.arange(T, device=device)
        # Block key summaries (mean of real keys in each block).
        pad = n_blocks * bs - T
        k_pad = F.pad(k, (0, 0, 0, pad)) if pad else k
        block_counts = torch.clamp(
            torch.tensor([min(bs, T - j * bs) for j in range(n_blocks)], device=device,
                         dtype=q.dtype), min=1.0)
        summaries = k_pad.view(B, H, n_blocks, bs, D).sum(dim=3) / block_counts[None, None, :, None]
        block_scores = torch.einsum("bhtd,bhnd->bhtn", q, summaries) / (D ** 0.5)
        block_end = (torch.arange(n_blocks, device=device) + 1) * bs - 1      # (nb,)
        completed = block_end[None, :] <= positions[:, None]                 # (T, nb)
        block_scores = block_scores.masked_fill(~completed[None, None], float("-inf"))
        kk = min(self.ssa_topk_blocks, n_blocks)
        topv, topi = torch.topk(block_scores, k=kk, dim=-1)                  # (B,H,T,kk)
        block_of_pos = positions // bs                                       # (T,)
        # A selected block counts only if its score was finite (early queries
        # have fewer than kk completed blocks; topk then returns -inf padding).
        in_selected_block = (
            ((block_of_pos[None, None, None, :] == topi.unsqueeze(-1))
             & (topv.unsqueeze(-1) > float("-inf"))).any(dim=3)
        )
        causal = positions[None, :] <= positions[:, None]                    # (T_q, T_pos)
        local = causal & (positions[None, :] > positions[:, None] - self.ssa_local_window)
        sinks = causal & (positions[None, :] < self.ssa_sinks)
        allowed = (local | sinks)[None, None] | in_selected_block
        return allowed & causal[None, None]

    def _ssa_attention(self, q, k, v):
        mask = self._ssa_allowed_mask(q, k)
        scores = torch.einsum("bhtd,bhsd->bhts", q, k) / (q.size(-1) ** 0.5)
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = self.attn_dropout(probs) if self.training else probs
        return torch.einsum("bhts,bhsd->bhtd", probs, v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if self.attn_type == "mla":
            q = self.q_up(self.q_down(x)).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k, v = self.expand_kv(self.kv_down(x))
        else:
            # (B, n_head, T, head_dim)
            q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k, v = self.kv_proj(x).chunk(2, dim=-1)
            k = k.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            if self.n_kv < self.n_head:  # GQA: share each KV head across its group
                rep = self.n_head // self.n_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
        self.last_aux_loss = None
        if getattr(self, "q_norm", None) is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.pos_type == "rope":
            q = self._apply_rope(q)
            k = self._apply_rope(k)
        if self.attn_type == "dsa":
            y = self._dsa_attention(x, q, k, v)
        elif self.attn_type == "ssa":
            y = self._ssa_attention(q, k, v)  # (B,H,T,D), mask built causally inside
        else:
            # is_causal=True => position t can only attend to positions <= t.
            # This is the single most important line in the file: remove it and
            # the model cheats by looking at the answer.
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


def _default_hidden(cfg: GPTConfig, in_dim: int, hidden_dim: int | None) -> int:
    if hidden_dim is not None:
        return hidden_dim
    if cfg.mlp_hidden_dim is not None:
        return cfg.mlp_hidden_dim
    h = int(2 * (4 * in_dim) / 3)
    return ((h + 7) // 8) * 8  # round up to a multiple of 8


class SwiGLU(nn.Module):
    """SwiGLU MLP: down(silu(gate(x)) * up(x)), no biases (modern default)."""

    def __init__(self, cfg: GPTConfig, hidden_dim: int | None = None,
                 in_dim: int | None = None, out_dim: int | None = None):
        super().__init__()
        in_dim = in_dim or cfg.n_embd
        out_dim = out_dim or cfg.n_embd
        hidden_dim = _default_hidden(cfg, in_dim, hidden_dim)
        self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, out_dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class SiTUGLU(nn.Module):
    """Kimi K3 SiTU-GLU: soft-capped SwiGLU with bounded output (<= beta1*beta2).

    gate' = beta1 * tanh(gate/beta1) * sigmoid(gate)   (SiTU, beta1=4 in K3)
    up'   = beta2 * tanh(up/beta2)                     (beta2=25 in K3)
    out   = down(gate' * up')
    Matches SwiGLU near the origin, smoothly caps outliers (no hard clamp,
    gradients stay nonzero away from saturation)."""

    def __init__(self, cfg: GPTConfig, hidden_dim: int | None = None,
                 in_dim: int | None = None, out_dim: int | None = None):
        super().__init__()
        in_dim = in_dim or cfg.n_embd
        out_dim = out_dim or cfg.n_embd
        hidden_dim = _default_hidden(cfg, in_dim, hidden_dim)
        self.beta1 = cfg.situ_beta1
        self.beta2 = cfg.situ_beta2
        self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, out_dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        g = self.gate(x)
        gate_a = self.beta1 * torch.tanh(g / self.beta1) * torch.sigmoid(g)
        u = self.beta2 * torch.tanh(self.up(x) / self.beta2)
        return self.drop(self.down(gate_a * u))


class Expert(nn.Module):
    """One fine-grained MoE expert: same shape as the dense MLP, just looped."""

    def __init__(self, cfg: GPTConfig, in_dim: int | None = None, out_dim: int | None = None):
        super().__init__()
        in_dim = in_dim or cfg.n_embd
        out_dim = out_dim or cfg.n_embd
        if cfg.mlp_type == "swiglu":
            self.net = SwiGLU(cfg, hidden_dim=cfg.moe_expert_dim or 2 * in_dim,
                              in_dim=in_dim, out_dim=out_dim)
            return
        if cfg.mlp_type == "situ":
            self.net = SiTUGLU(cfg, hidden_dim=cfg.moe_expert_dim or 2 * in_dim,
                               in_dim=in_dim, out_dim=out_dim)
            return
        dim = cfg.moe_expert_dim or 2 * in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.GELU(),
            nn.Linear(dim, out_dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class MoE(nn.Module):
    """DeepSeekMoE-style layer: always-on shared expert(s) + routed experts.

    - Routing scores use sigmoid (not softmax); top-k selection uses
      score + a per-expert bias that is NOT trained by gradient descent.
    - **Auxiliary-loss-free balancing:** in training, after each forward the
      bias is nudged by +/- gamma depending on whether that expert was
      under/over its fair share of this batch's selections. No aux loss term.
    - Toy-scale implementation loops over experts (fine at our sizes);
      production uses grouped GEMM kernels.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.n_routed = cfg.moe_experts
        self.topk = cfg.moe_topk
        self.gamma = cfg.moe_balance_gamma
        self.balance_mode = cfg.moe_balance_mode
        self.latent_dim = cfg.moe_latent_dim
        expert_dim = self.latent_dim or cfg.n_embd
        self.router = nn.Linear(cfg.n_embd, cfg.moe_experts, bias=False)
        self.experts = nn.ModuleList(
            Expert(cfg, in_dim=expert_dim, out_dim=expert_dim) for _ in range(cfg.moe_experts))
        self.shared_experts = nn.ModuleList(
            Expert(cfg, in_dim=expert_dim, out_dim=expert_dim) for _ in range(cfg.moe_shared_experts))
        if self.latent_dim:
            self.down_proj = nn.Linear(cfg.n_embd, self.latent_dim, bias=False)
            self.up_proj = nn.Linear(self.latent_dim, cfg.n_embd, bias=False)
        self.register_buffer("expert_bias", torch.zeros(cfg.moe_experts))
        self.last_expert_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        tokens = x.view(-1, C)
        scores = torch.sigmoid(self.router(tokens))                    # (N, E)
        if self.balance_mode == "quantile" and self.training:
            # K3 quantile balancing: per-expert threshold at the (1 - topk/E)
            # quantile of this batch's scores, so each expert clears its own
            # bar for roughly an equal share of tokens. Stored bias reuses
            # the same thresholds at eval time.
            q_level = 1.0 - self.topk / self.n_routed
            with torch.no_grad():
                thresholds = torch.quantile(scores.float(), q_level, dim=0)
                self.expert_bias.copy_(-thresholds)
        topv, topi = torch.topk(scores + self.expert_bias, k=self.topk, dim=-1)
        weights = scores.gather(1, topi)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        counts = torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
        for e in range(self.n_routed):
            counts[e] = (topi == e).sum()
        self.last_expert_counts = counts.detach()
        if self.training and self.balance_mode == "bias" and self.gamma > 0:
            with torch.no_grad():
                expected = counts.sum() / self.n_routed
                self.expert_bias.add_(torch.sign(expected - counts.float()) * self.gamma)
        if self.latent_dim:
            tokens = self.down_proj(tokens)

        out = torch.zeros_like(tokens)
        for e, expert in enumerate(self.experts):
            mask = topi == e
            if not mask.any():
                continue
            tok_idx, slot_idx = torch.where(mask)
            w = weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, expert(tokens[tok_idx]) * w)
        for shared in self.shared_experts:
            out = out + shared(tokens)
        if self.latent_dim:
            out = self.up_proj(out)
        return out.view(B, T, C)


class Block(nn.Module):
    """Pre-norm block: x = x + attn(norm(x)); x = x + mlp(norm(x))."""

    def __init__(self, cfg: GPTConfig, layer_idx: int = 0):
        super().__init__()
        self.ln1 = _make_norm(cfg)
        self.attn = _make_attn(cfg, layer_idx)
        self.ln2 = _make_norm(cfg)
        if cfg.moe_experts > 0:
            self.mlp = MoE(cfg)
        elif cfg.mlp_type == "situ":
            self.mlp = SiTUGLU(cfg)
        elif cfg.mlp_type == "swiglu":
            self.mlp = SwiGLU(cfg)
        else:
            self.mlp = MLP(cfg)
        self.gradient_checkpointing = False
        # AttnRes pseudo-query (learned): scores depth-mixing weights per block.
        self.attn_res_w = nn.Parameter(torch.zeros(cfg.n_embd)) if cfg.attn_residuals else None

    def _forward_inner(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def forward_with_context(self, outputs: list[torch.Tensor]):
        """AttnRes path: block input = softmax-weighted mix of embedding +
        all previous block outputs, scored by this block's pseudo-query."""
        stacked = torch.stack(outputs, dim=0)                    # (L,B,T,C)
        scores = torch.einsum("lbtc,c->lbt", stacked, self.attn_res_w)
        weights = torch.softmax(scores, dim=0)
        h = (stacked * weights.unsqueeze(-1)).sum(dim=0)
        if self.gradient_checkpointing and self.training:
            return _ckpt(self._forward_inner, h, use_reentrant=False)
        return self._forward_inner(h)

    def forward(self, x):
        if self.gradient_checkpointing and self.training:
            return _ckpt(self._forward_inner, x, use_reentrant=False)
        return self._forward_inner(x)


class NgramEmbedding(nn.Module):
    """Qwen4-style hashed bigram/trigram embeddings (lite).

    A single table of `ngram_vocab_size` rows split in half: the first half
    is indexed by a hash of (prev_token, token), the second by a hash of
    (prev2, prev, token). The two embeddings are summed and added to the
    residual stream after block 0 (i.e. at the input of layer 2), giving the
    model cheap memorization capacity for common token sequences without
    extra attention/MLP compute. Hashing is pure integer arithmetic, so
    indices are identical across devices/runs for a given table size.
    Positions without enough history hash with 0 predecessors (causal: the
    embedding at position i only depends on tokens <= i).
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.ngram_vocab_size >= 4, "ngram_vocab_size must be >= 4 (split in half)"
        self.vocab_size = cfg.ngram_vocab_size
        self.embedding = nn.Embedding(cfg.ngram_vocab_size, cfg.n_embd)
        self.scale = nn.Parameter(torch.ones(1))

    def indices(self, idx: torch.Tensor):
        """(B,T) token ids -> (bigram_idx, trigram_idx), both (B,T) long."""
        half = self.vocab_size // 2
        prev = torch.cat([torch.zeros_like(idx[:, :1]), idx[:, :-1]], dim=1)
        prev2 = torch.cat([torch.zeros_like(idx[:, :2]), idx[:, :-2]], dim=1) \
            if idx.shape[1] >= 2 else torch.zeros_like(idx)
        # Multiplicative mix (Knuth-style), then modulo into each half-table.
        bigram = (prev * 1_000_003 + idx * 9_176_261) % half
        trigram = half + (prev2 * 97_409 + prev * 1_000_003 + idx * 9_176_261) % (self.vocab_size - half)
        return bigram, trigram

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bigram, trigram = self.indices(idx)
        return self.scale * (self.embedding(bigram) + self.embedding(trigram))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Learned absolute positions only for pos_type="learned"; RoPE carries
        # position inside attention instead (no table, extrapolates better).
        self.pos_embedding = (nn.Embedding(cfg.block_size, cfg.n_embd)
                              if cfg.pos_type == "learned" else None)
        # Qwen4-style n-gram embeddings: hashed bigram/trigram table injected
        # after block 0 (input of layer 2). None when ngram_vocab_size == 0.
        self.ngram_embedding = NgramEmbedding(cfg) if cfg.ngram_vocab_size > 0 else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, layer_idx=i) for i in range(cfg.n_layer))
        # MTP (multi-token prediction): one extra block per extra-token depth.
        # Depth d consumes [prev_hidden || embed(token_{t+d})] and predicts
        # token_{t+d+1}; embedding + LM head + final norm stay shared.
        self.mtp_blocks = nn.ModuleList(
            Block(cfg, layer_idx=cfg.n_layer + i) for i in range(cfg.mtp_depth))
        self.mtp_proj = nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False)
        self.ln_f = _make_norm(cfg)
        # LM head, weight-tied to token embedding (same tensor, not a copy).
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        for mod in self.modules():  # KDA decay starts near 1 (long memory), not 0.5
            if isinstance(mod, KDAAttention):
                mod.alpha_proj.bias.data.fill_(3.0)

    def enable_gradient_checkpointing(self):
        for block in self.blocks:
            block.gradient_checkpointing = True
        for block in self.mtp_blocks:
            block.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        for block in self.blocks:
            block.gradient_checkpointing = False
        for block in self.mtp_blocks:
            block.gradient_checkpointing = False

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _dsa_aux_loss(self):
        """Mean DSA indexer KL aux loss over all DSA attention modules that
        ran in this forward (None when attn_type is not dsa/hybrid_dsa)."""
        losses = [m.last_aux_loss for m in self.modules()
                  if isinstance(m, CausalSelfAttention) and m.last_aux_loss is not None]
        return torch.stack(losses).mean() if losses else None

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                return_aux: bool = False):
        """Main next-token logits (+ loss). If mtp_depth>0 and targets given,
        loss also includes mtp_weight * mean(aux losses for t+2, t+3, ...).
        return_aux=True also returns the list of auxiliary logits (tests /
        future speculative decoding; generate() ignores them for now)."""
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.cfg.block_size}"
            )
        x = self.token_embedding(idx)
        if self.pos_embedding is not None:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_embedding(pos)  # (B, T, C)
        x = self.drop(x)
        if self.cfg.attn_residuals:
            histories = [x]
            for block in self.blocks:
                x = block.forward_with_context(histories)
                histories.append(x)
        else:
            for i, block in enumerate(self.blocks):
                x = block(x)
                if i == 0 and self.ngram_embedding is not None:
                    x = x + self.ngram_embedding(idx)
        hidden = self.ln_f(x)
        logits = self.lm_head(hidden)  # (B, T, vocab_size)
        loss = None
        aux_logits: list[torch.Tensor] = []
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            if self.cfg.mtp_depth > 0:
                # Full token stream incl. the one-past-the-end target token.
                full = torch.cat([idx, targets[:, -1:]], dim=1)  # (B, T+1)
                emb_all = self.token_embedding(full)
                prev = hidden
                aux_losses = []
                for depth, block in enumerate(self.mtp_blocks, start=1):
                    # At position t, input embed is token_{t+depth} (known at
                    # training time; causal block => no leakage of token_{t+depth+1}).
                    if depth > 1:
                        emb_all = F.pad(emb_all, (0, 0, 0, depth - 1))
                    emb_d = emb_all[:, depth:depth + T]
                    prev = block(self.mtp_proj(torch.cat([prev, emb_d], dim=-1)))
                    logits_d = self.lm_head(self.ln_f(prev))
                    aux_logits.append(logits_d)
                    labels_d = full[:, 1 + depth:1 + depth + (T - depth)]
                    aux_losses.append(F.cross_entropy(
                        logits_d[:, :T - depth].reshape(-1, logits_d.size(-1)),
                        labels_d.reshape(-1)))
                loss = loss + self.cfg.mtp_weight * torch.stack(aux_losses).mean()
            dsa_aux = self._dsa_aux_loss()
            if dsa_aux is not None and self.cfg.dsa_aux_weight > 0:
                loss = loss + self.cfg.dsa_aux_weight * dsa_aux
        if return_aux:
            return logits, loss, aux_logits
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
        """Sample autoregressively. idx: (B, T) long tensor on the model's device."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            if top_p is not None:
                probs = F.softmax(logits, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = cum - sorted_probs > top_p  # keep the token that crosses top_p
                sorted_probs[mask] = 0.0
                sorted_idx = sorted_idx  # silence linters; order restored below via scatter
                probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
                logits = torch.log(probs.clamp_min(1e-12))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
