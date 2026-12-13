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
    attn_type: str = "mha"            # "mha" | "gqa" | "mla" | "ssa"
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
    mlp_type: str = "gelu"            # "gelu" | "swiglu"
    mlp_hidden_dim: int | None = None # SwiGLU hidden; None -> 8/3 * n_embd rounded to /8
    mtp_depth: int = 0                # >0: extra blocks predict t+2, t+3, ...
    mtp_weight: float = 0.3           # loss weight on auxiliary MTP losses
    moe_experts: int = 0              # >0: routed experts replace the dense MLP
    moe_topk: int = 2
    moe_shared_experts: int = 1       # always-on shared experts (DeepSeekMoE)
    moe_expert_dim: int | None = None # None -> 2*n_embd
    moe_balance_gamma: float = 0.01   # aux-loss-free bias nudge per training step

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, "n_embd must divide evenly by n_head"
        assert self.attn_type in ("mha", "gqa", "mla", "ssa"), self.attn_type
        assert self.ssa_block_size > 0 and self.ssa_topk_blocks > 0
        assert self.ssa_local_window > 0 and self.ssa_sinks >= 0
        assert self.norm_type in ("layer", "rms"), self.norm_type
        assert self.pos_type in ("learned", "rope"), self.pos_type
        assert self.mlp_type in ("gelu", "swiglu"), self.mlp_type
        if self.pos_type == "rope":
            assert (self.n_embd // self.n_head) % 2 == 0, "RoPE needs even head_dim"
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_head
        assert self.n_head % self.n_kv_heads == 0, "n_head must divide by n_kv_heads"
        if self.attn_type == "mla":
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
        self.attn_type = cfg.attn_type
        self.n_kv = cfg.n_head if cfg.attn_type == "mla" else cfg.n_kv_heads
        if self.attn_type == "mla":
            self.q_down = nn.Linear(cfg.n_embd, cfg.q_latent_dim, bias=False)
            self.q_up = nn.Linear(cfg.q_latent_dim, cfg.n_head * self.head_dim, bias=False)
            self.kv_down = nn.Linear(cfg.n_embd, cfg.kv_latent_dim, bias=False)
            self.k_up = nn.Linear(cfg.kv_latent_dim, cfg.n_head * self.head_dim, bias=False)
            self.v_up = nn.Linear(cfg.kv_latent_dim, cfg.n_head * self.head_dim, bias=False)
        else:
            self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
            self.kv_proj = nn.Linear(cfg.n_embd, 2 * self.n_kv * self.head_dim, bias=False)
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
        if self.pos_type == "rope":
            q = self._apply_rope(q)
            k = self._apply_rope(k)
        if self.attn_type == "ssa":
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


class SwiGLU(nn.Module):
    """SwiGLU MLP: down(silu(gate(x)) * up(x)), no biases (modern default)."""

    def __init__(self, cfg: GPTConfig, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = cfg.mlp_hidden_dim
        if hidden_dim is None:
            hidden_dim = int(2 * (4 * cfg.n_embd) / 3)
            hidden_dim = ((hidden_dim + 7) // 8) * 8  # round up to a multiple of 8
        self.gate = nn.Linear(cfg.n_embd, hidden_dim, bias=False)
        self.up = nn.Linear(cfg.n_embd, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class Expert(nn.Module):
    """One fine-grained MoE expert: same shape as the dense MLP, just looped."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.mlp_type == "swiglu":
            self.net = SwiGLU(cfg, hidden_dim=cfg.moe_expert_dim or 2 * cfg.n_embd)
            return
        dim = cfg.moe_expert_dim or 2 * cfg.n_embd
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, dim),
            nn.GELU(),
            nn.Linear(dim, cfg.n_embd),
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
        self.router = nn.Linear(cfg.n_embd, cfg.moe_experts, bias=False)
        self.experts = nn.ModuleList(Expert(cfg) for _ in range(cfg.moe_experts))
        self.shared_experts = nn.ModuleList(
            Expert(cfg) for _ in range(cfg.moe_shared_experts))
        self.register_buffer("expert_bias", torch.zeros(cfg.moe_experts))
        self.last_expert_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        tokens = x.view(-1, C)
        scores = torch.sigmoid(self.router(tokens))                    # (N, E)
        topv, topi = torch.topk(scores + self.expert_bias, k=self.topk, dim=-1)
        weights = scores.gather(1, topi)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        counts = torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
        for e in range(self.n_routed):
            counts[e] = (topi == e).sum()
        self.last_expert_counts = counts.detach()
        if self.training and self.gamma > 0:
            with torch.no_grad():
                expected = counts.sum() / self.n_routed
                self.expert_bias.add_(torch.sign(expected - counts.float()) * self.gamma)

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
        return out.view(B, T, C)


class Block(nn.Module):
    """Pre-norm block: x = x + attn(norm(x)); x = x + mlp(norm(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = _make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = _make_norm(cfg)
        if cfg.moe_experts > 0:
            self.mlp = MoE(cfg)
        elif cfg.mlp_type == "swiglu":
            self.mlp = SwiGLU(cfg)
        else:
            self.mlp = MLP(cfg)
        self.gradient_checkpointing = False

    def _forward_inner(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def forward(self, x):
        if self.gradient_checkpointing and self.training:
            return _ckpt(self._forward_inner, x, use_reentrant=False)
        return self._forward_inner(x)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Learned absolute positions only for pos_type="learned"; RoPE carries
        # position inside attention instead (no table, extrapolates better).
        self.pos_embedding = (nn.Embedding(cfg.block_size, cfg.n_embd)
                              if cfg.pos_type == "learned" else None)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        # MTP (multi-token prediction): one extra block per extra-token depth.
        # Depth d consumes [prev_hidden || embed(token_{t+d})] and predicts
        # token_{t+d+1}; embedding + LM head + final norm stay shared.
        self.mtp_blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.mtp_depth))
        self.mtp_proj = nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False)
        self.ln_f = _make_norm(cfg)
        # LM head, weight-tied to token embedding (same tensor, not a copy).
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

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
        for block in self.blocks:
            x = block(x)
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
