"""The encoder body: conv stem, rotary self-attention, and the Conformer block.

Ordered by data flow -- `ConvSubsampler` (log-mel -> encoder-width features) feeds a stack
of `ConformerBlock`s, each of which uses `MultiHeadSelfAttention`.

Three design decisions run through this file.

**Center preservation (stem).** Every conv uses an odd kernel with `padding=(K-1)//2`, so
a strided conv maps output index `j` to input index `j * stride`; composing them gives
output frame `j` <-> mel frame `j * S` <-> sample `j * samples_per_frame`. A block
"patchify" (reshape T into T/P groups) instead centers token `j` at `j*P + P/2`, a
half-patch offset -- at 50 Hz that is 10 ms, one full MIDI tick of systematic onset lag.

**Normalization only inside residual branches.** The stem has no norm at all (the Whisper
pattern, `conv -> GELU -> conv -> GELU -> project`): a non-residual norm there would divide
each frame by its own magnitude and discard loudness, which is what the velocity head
predicts. In the body, every norm sits inside a branch and each block is exactly
`x = x + branch(x)`, so the identity path carries magnitude through untouched. The stock
Conformer instead ends each block with a `final_layer_norm` *outside* the residual,
re-normalizing the residual stream once per layer -- the mechanism behind measured gradient
decay in deep stacks. One norm is applied after the whole stack instead.

**RMSNorm everywhere; no BatchNorm, no GroupNorm.** BatchNorm reduces over (batch, time):
it differs train vs eval, averages padded frames into its statistics, couples samples in a
batch, and is not shift-equivariant. GroupNorm fixes the batch coupling but still reduces
over time, so it is not a fix. Normalizing pointwise in time -- over channels only -- is
the property that matters. ESPnet ships the same conv-module swap as `use_layer_norm_in_conv`.

Attention is written directly against `F.scaled_dot_product_attention`: fused,
padding-correct via a boolean key mask, and needing no monkeypatch (the host's other
encoder has to patch HF, which ships an eager attention). RoPE adds no parameters and
survives a frontend/shared split cleanly, since positions are recomputed from the sequence
rather than held in a buffer of learned embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BestRQMusicConfig


# --------------------------------------------------------------------------- #
# Stem: log-mel -> encoder-width features
# --------------------------------------------------------------------------- #
class ConvSubsampler(nn.Module):
    """log-mel [B, n_mels, T_mel] -> [B, T_enc, hidden_size], T_enc = T_mel // S.

    Frequency is always halved twice (n_mels -> n_mels/4); time is strided by
    `cfg.time_strides`, whose product is `cfg.subsample_factor`.
    """

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        k = cfg.conv_stem_kernel
        pad = (k - 1) // 2
        c = cfg.conv_channels
        s1, s2 = cfg.time_strides

        # stride is (freq, time): freq is hardcoded 2 in both layers, time is configurable.
        self.conv1 = nn.Conv2d(1, c, kernel_size=k, stride=(2, s1), padding=pad)
        self.conv2 = nn.Conv2d(c, c, kernel_size=k, stride=(2, s2), padding=pad)
        self.act = nn.GELU()
        # The 4 is the two frequency strides above, 2 x 2 -- n_mels -> n_mels/2 -> n_mels/4
        self.proj = nn.Linear(c * (cfg.n_mels // 4), cfg.hidden_size)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.unsqueeze(1)                      # [B, 1, F, T]
        x = self.act(self.conv1(x))               # [B, C, F/2, T/s1]
        x = self.act(self.conv2(x))               # [B, C, F/4, T/S]
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)   # [B, T, C*F]
        return self.proj(x)                       # [B, T, d]


# --------------------------------------------------------------------------- #
# Rotary self-attention
# --------------------------------------------------------------------------- #
class RotaryEmbedding(nn.Module):
    """Standard RoPE. Returns (cos, sin) broadcastable to [B, H, T, head_dim]."""

    def __init__(self, head_dim: int, theta: float = 10_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))       # [T, hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)                # [T, hd]
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class MultiHeadSelfAttention(nn.Module):
    """[B, T, d] -> [B, T, d]. `attention_mask` is bool [B, T], True = real frame."""

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.attention_dropout = cfg.attention_dropout   # float: SDPA dropout_p, not a module
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.rotary = RotaryEmbedding(self.head_dim, cfg.rope_theta)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, _ = x.shape

        def heads(proj):
            return proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = heads(self.q_proj), heads(self.k_proj), heads(self.v_proj)

        cos, sin = self.rotary(t, x.device, x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # Bool key mask [B, 1, 1, T] (True = attend). Masks keys only, so it broadcasts
        # across query rows -- the form SDPA dispatches to a memory-efficient kernel on.
        attn_mask = None if attention_mask is None else attention_mask[:, None, None, :].bool()
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(out)


# --------------------------------------------------------------------------- #
# Conformer block
# --------------------------------------------------------------------------- #
class FeedForward(nn.Module):
    """Pre-norm FFN branch: RMSNorm -> Linear up -> SiLU -> Linear down."""

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        d, h = cfg.hidden_size, cfg.hidden_size * cfg.ffn_expansion
        self.norm = nn.RMSNorm(d)
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.SiLU(), nn.Dropout(cfg.ffn_dropout),
            nn.Linear(h, d), nn.Dropout(cfg.ffn_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class ConvModule(nn.Module):
    """Pre-norm conv branch: pointwise-GLU -> depthwise -> RMSNorm -> SiLU -> pointwise.

    Op-for-op the Conformer conv module (Gulati et al. 2020 Fig. 2), except its BatchNorm
    is an RMSNorm here. `bias=False` on all three convs, matching the reference.

    The padding mask is OURS, not inherited: HF's `Wav2Vec2ConformerConvolutionModule.forward`
    takes no mask at all, so padded frames smear into real ones through the depthwise
    kernel (15 frames each side at k=31). Zeroing them before that conv prevents it.
    """

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        d, k = cfg.hidden_size, cfg.conv_kernel_size
        self.norm = nn.RMSNorm(d)
        self.pointwise1 = nn.Conv1d(d, 2 * d, kernel_size=1, bias=False)
        self.depthwise = nn.Conv1d(
            d, d, kernel_size=k, padding=(k - 1) // 2, groups=d, bias=False
        )
        self.conv_norm = nn.RMSNorm(d)          # over channels, per (b, t)
        self.act = nn.SiLU()
        self.pointwise2 = nn.Conv1d(d, d, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(cfg.conv_dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)                    # [B, d, T]
        h = F.glu(self.pointwise1(h), dim=1)                # [B, d, T]
        if attention_mask is not None:
            h = h * attention_mask[:, None, :].to(h.dtype)
        h = self.depthwise(h)
        h = self.conv_norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.pointwise2(self.act(h))
        return self.dropout(h.transpose(1, 2))              # [B, T, d]


class ConformerBlock(nn.Module):
    """x = x + ½FFN; x = x + MHSA; x = x + Conv; x = x + ½FFN.  No trailing norm."""

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        self.ffn1 = FeedForward(cfg)
        self.attn_norm = nn.RMSNorm(cfg.hidden_size)
        self.attn = MultiHeadSelfAttention(cfg)
        self.attn_dropout = nn.Dropout(cfg.attention_dropout)
        self.conv = ConvModule(cfg)
        self.ffn2 = FeedForward(cfg)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn_dropout(self.attn(self.attn_norm(x), attention_mask))
        x = x + self.conv(x, attention_mask)
        x = x + 0.5 * self.ffn2(x)
        return x
