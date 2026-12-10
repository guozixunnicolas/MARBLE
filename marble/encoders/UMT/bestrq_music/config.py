"""Configuration for the BestRQ_Music encoder: what the network is (front-end, stem,
Conformer body, frontend/shared split).
"""

from dataclasses import dataclass


# Time strides for the two stem conv layers, per subsample factor S. Their product is S.
# Restricted to {1, 2, 4} so that frame_rate = 100/S is an integer that divides the
# 100 Hz MIDI tick grid exactly -- see `frame_rate_hz`.
_TIME_STRIDES: dict[int, tuple[int, int]] = {1: (1, 1), 2: (2, 1), 4: (2, 2)}


@dataclass
class BestRQMusicConfig:
    """Encoder hyperparameters.

    Frame-rate contract: the mel front-end runs at `sample_rate / hop_length` (100 Hz at
    the defaults) and the stem subsamples time by `subsample_factor`, so
    `frame_rate_hz = 100 / S` and `samples_per_frame = hop_length * S`. Output frame `j`
    is centered on input sample `j * samples_per_frame` (the stem is center-preserving),
    which is the convention a host's sample->frame mask and position ids assume.
    """

    # --- audio front-end -------------------------------------------------------
    sample_rate: int = 24_000
    n_fft: int = 2048
    hop_length: int = 240              # 24000/240 = 100 Hz mel = 10 ms = MIDI tick grid
    n_mels: int = 128
    # No input normalization (MusicFM divides by global dataset statistics). It matters for
    # BEST-RQ's random-projection quantizer: its L2 norm cancels a global scale but not a
    # global mean offset. Whether the offset matters on our data is not yet measured.

    # --- stem ------------------------------------------------------------------
    subsample_factor: int = 2          # S in {1, 2, 4} -> 100 / 50 / 25 Hz
    conv_channels: int = 64
    conv_stem_kernel: int = 3          # odd -> center-preserving with pad=(K-1)//2

    # --- Conformer body (defaults = the "83M" preset) ----------------------------
    hidden_size: int = 384
    num_layers: int = 24
    num_heads: int = 6
    ffn_expansion: int = 4
    conv_kernel_size: int = 31         # odd; depthwise conv in the conformer conv module
    rope_theta: float = 10_000.0

    attention_dropout: float = 0.0     # attention WEIGHTS (SDPA) + the attention branch output
    ffn_dropout: float = 0.0           # both dropouts inside each FeedForward
    conv_dropout: float = 0.0          # conv-module branch output

    # USM-style frontend/shared split: the first K blocks are the "frontend" half.
    n_frontend_layers: int = 1

    def __post_init__(self) -> None:
        if self.subsample_factor not in _TIME_STRIDES:
            raise ValueError(
                f"subsample_factor must be one of {sorted(_TIME_STRIDES)}, "
                f"got {self.subsample_factor} (frame rate must divide 100 Hz exactly)"
            )
        if self.hidden_size % self.num_heads:
            raise ValueError(
                f"hidden_size {self.hidden_size} must be divisible by num_heads {self.num_heads}"
            )
        if (self.hidden_size // self.num_heads) % 2:
            raise ValueError(
                f"head_dim {self.hidden_size // self.num_heads} must be even (RoPE rotates pairs)"
            )
        if self.conv_kernel_size % 2 == 0 or self.conv_stem_kernel % 2 == 0:
            raise ValueError("conv kernels must be odd (center-preserving 'same' padding)")
        if not 0 <= self.n_frontend_layers <= self.num_layers:
            raise ValueError(
                f"n_frontend_layers must be in [0, {self.num_layers}], got {self.n_frontend_layers}"
            )
        if self.n_mels % 4:
            raise ValueError("n_mels must be divisible by 4 (two freq-stride-2 stem layers)")

    # --- derived shape contract ------------------------------------------------

    @property
    def mel_rate_hz(self) -> float:
        """Frame rate of the mel front-end, before subsampling."""
        return self.sample_rate / self.hop_length

    @property
    def frame_rate_hz(self) -> float:
        """Frame rate of the encoder output."""
        return self.mel_rate_hz / self.subsample_factor

    @property
    def samples_per_frame(self) -> int:
        """Output frame `j` is centered on input sample `j * samples_per_frame`."""
        return self.hop_length * self.subsample_factor

    @property
    def output_dim(self) -> int:
        return self.hidden_size

    @property
    def time_strides(self) -> tuple[int, int]:
        return _TIME_STRIDES[self.subsample_factor]


# Size presets, named by encoder parameter count: 24 Conformer blocks of ~23*d^2 each
# (two FFNs 16d^2, attention 4d^2, conv module 3d^2) plus the conv stem.
#   preset   hidden  layers  heads
#   37M       256      24      4
#   83M       384      24      6     <- the class defaults
#   146M      512      24      8
ENCODER_PRESETS: dict[str, dict] = {
    "37M": dict(hidden_size=256, num_layers=24, num_heads=4),
    "83M": dict(hidden_size=384, num_layers=24, num_heads=6),
    "146M": dict(hidden_size=512, num_layers=24, num_heads=8),
}


def from_preset(preset: str, **overrides) -> BestRQMusicConfig:
    """Build a config from a named preset, with optional per-field overrides."""
    if preset not in ENCODER_PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choices: {sorted(ENCODER_PRESETS)}")
    return BestRQMusicConfig(**{**ENCODER_PRESETS[preset], **overrides})
