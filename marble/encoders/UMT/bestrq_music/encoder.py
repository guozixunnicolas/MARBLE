"""The log-mel front-end, the encoder, and its USM frontend/shared split views.

Ordered by data flow: `LogMelSpectrogram` -> `ConvSubsampler` (in conformer.py) -> a stack
of `ConformerBlock`s -> one final RMSNorm.

Log-mel rather than raw waveform, for the reason every working system uses it: BEST-RQ
uses 80-dim log-mel filterbanks, USM 128-dim, MusicFM 128-dim. A learned filterbank needs
far more data than a transcription corpus provides.

`split(K)` returns two `nn.Module` views over the *same* parameter tensors: a frontend
(mel + conv_subsample + first K blocks) and a shared half (remaining blocks + final norm).
The views are handed back as a plain tuple and stored unregistered, so the encoder's
`state_dict` contains every parameter exactly once -- registering them would duplicate
keys. The split exists because a symbolic (MIDI) branch is meant to feed the *shared* half
directly, bypassing the audio frontend. Both halves take `(x, attention_mask=...)` with a
frame-level boolean mask (True = real frame).
"""

import torch
import torch.nn as nn
import torchaudio

from .config import BestRQMusicConfig
from .conformer import ConformerBlock, ConvSubsampler


class LogMelSpectrogram(nn.Module):
    """audio [B, T_samples] (or mono [B, 1, T_samples]) -> log-mel [B, n_mels, T_mel] 
    at `cfg.mel_rate_hz`.

    `center=True` (the torchaudio default) puts mel frame `t` at sample `t * hop_length`,
    edges included -- the centering convention the whole frame/sample mapping rests on.
    It also yields ``T//hop + 1`` frames, the last centered at sample ``T`` with half its
    window being padding; that one is dropped, as MusicFM does.

    PRECONDITION: ``T`` is a multiple of ``samples_per_frame`` (= hop * S). Then the drop
    leaves exactly ``T // samples_per_frame`` encoder frames -- what a host's sample->frame
    mask assumes -- and ``T_mel`` divides by ``S``, which `stack_frames` needs to emit one
    quantizer target per output frame. Off-multiple input desyncs the two by a frame and
    would otherwise fail as a shape mismatch deep inside attention.
    """

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB()
        self.samples_per_frame = cfg.samples_per_frame

    # Worked example of the framing and the `[..., :-1]` below.
    # Toy sizes for legibility -- T=12 samples, hop_length=2, n_fft=4, S=2
    # (so samples_per_frame = hop * S = 4). Real defaults are hop=240, n_fft=2048.
    #
    # center=True pads n_fft//2 = 2 on EACH side, giving length T + n_fft = 16:
    #
    #   padded idx :   0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
    #   padded val : pad  pad    0    1    2    3    4    5    6    7    8    9   10   11  pad  pad
    #                           |<------------ the T=12 real samples ------------>|
    #
    # Windows of length n_fft=4 slide with stride hop=2. A window starting at padded
    # index p is centered on original sample p (the left pad cancels the n_fft/2 offset):
    #
    #   w0 [pad pad  0   1 ]                          -> centers on sample 0
    #   w1      [ 0   1   2   3 ]                     -> centers on sample 2
    #   w2           [ 2   3   4   5 ]                -> centers on sample 4
    #   w3                [ 4   5   6   7 ]           -> centers on sample 6
    #   w4                     [ 6   7   8   9 ]      -> centers on sample 8
    #   w5                          [ 8   9  10  11 ] -> centers on sample 10
    #   w6                               [10  11 pad pad] -> centers on sample 12  <-- PAST THE END
    #
    # 7 windows = T//hop + 1. The +1 is a fencepost: centers land on every multiple of
    # hop from 0 THROUGH T inclusive, and the last one (sample 12) is one past the final
    # valid index (0..11), so over half its window is padding.
    #
    # `[..., :-1]` deletes exactly that trailing column -- one time step off the last
    # axis, mel bins and batch untouched. Nothing is lost: windows overlap n_fft/hop = 2x
    # here (8x at the real settings), so samples 10 and 11 are still carried by w5.
    #
    # Left with 6 frames on samples 0,2,4,6,8,10 = T//hop, an exact multiple of S=2, so
    # the stride-2 stem halves it cleanly to 3 encoder frames on samples 0,4,8 -- which is
    # T//samples_per_frame, matching the host's frame mask. That last step is only exact
    # when T//hop divides by S, i.e. when T is a multiple of samples_per_frame; hence the
    # check below.
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.dim() == 3:                                                                                                            
            if audio.shape[1] != 1:                                                                                                     
               raise ValueError(                                                                                                       
                    f"expected mono audio [B, T] or [B, 1, T], got {tuple(audio.shape)}"                                                
                )                                                                                                                       
            audio = audio.squeeze(1)    
        t = audio.shape[-1]
        if t % self.samples_per_frame:
            raise ValueError(
                f"audio length {t} must be a multiple of samples_per_frame "
                f"{self.samples_per_frame} (= hop_length * subsample_factor)"
            )
        return self.to_db(self.mel(audio))[..., :-1]


class AudioFrontend(nn.Module):
    """audio [B, T_samples] -> e [B, T_enc, d]. Mel + conv_subsample + the first K blocks."""

    def __init__(self, mel, conv_subsample, frontend_blocks) -> None:
        super().__init__()
        self.mel = mel
        self.conv_subsample = conv_subsample
        self.blocks = nn.ModuleList(frontend_blocks)

    def forward(
        self, audio: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.conv_subsample(self.mel(audio))
        for block in self.blocks:
            x = block(x, attention_mask)
        return x


class SharedEncoder(nn.Module):
    """e [B, T_enc, d] -> h [B, T_enc, d]. Remaining blocks + the single final norm."""

    def __init__(self, body_blocks, final_norm) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(body_blocks)
        self.final_norm = final_norm

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.final_norm(x)


class BestRQMusicEncoder(nn.Module):
    """Log-mel -> center-preserving ConvSubsampler -> Conformer stack -> RMSNorm.

    Shape contract (read off the config, not hardcoded):
        output_dim        = cfg.hidden_size
        frame_rate_hz     = sample_rate / (hop_length * subsample_factor)
        samples_per_frame = hop_length * subsample_factor
    Output frame `j` is centered on input sample `j * samples_per_frame`.
    """

    def __init__(self, cfg: BestRQMusicConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.output_dim = cfg.output_dim
        self.frame_rate_hz = cfg.frame_rate_hz
        self.samples_per_frame = cfg.samples_per_frame

        self.mel = LogMelSpectrogram(cfg)
        self.conv_subsample = ConvSubsampler(cfg)
        self.blocks = nn.ModuleList(ConformerBlock(cfg) for _ in range(cfg.num_layers))
        self.final_norm = nn.RMSNorm(cfg.hidden_size)

        # Plain tuple => unregistered => no duplicate state_dict keys.
        self.front_shared_split = self.split(cfg.n_frontend_layers)

    # -- primitives BEST-RQ masked prediction interposes on (the host's head) ----

    def mel_features(self, audio: torch.Tensor) -> torch.Tensor:
        """audio [B, T_samples] -> log-mel [B, n_mels, T_mel]. Separate from the body so
        BEST-RQ can label and mask the same tensor the encoder consumes."""
        return self.mel(audio)

    def encode_features(
        self, mel: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """log-mel [B, n_mels, T_mel] -> h [B, T_enc, d] (conv_subsample + all blocks + final norm)."""
        x = self.conv_subsample(mel)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.final_norm(x)

    # -- standard forward ------------------------------------------------------

    def frame_padding_mask(self, sample_mask: torch.Tensor) -> torch.Tensor:
        """Sample-level bool mask [B, T_samples] -> frame-level [B, T_enc], by sampling
        each frame's center. Mirrors the centering conv_subsample guarantees."""
        t = sample_mask.shape[1] // self.samples_per_frame
        centers = torch.arange(t, device=sample_mask.device) * self.samples_per_frame
        return sample_mask[:, centers]

    def forward(
        self,
        audio: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """audio [B, T_samples] (+ optional sample-level pad mask) -> h [B, T_enc, d].

        With `output_hidden_states`, returns every layer's output instead: num_layers + 1
        tensors [B, T_enc, d] -- the conv subsampler, then each block, the last after the
        final norm (so it equals h). Walking all blocks in order is the same computation as
        the frontend/shared split.
        """
        m = None if sample_mask is None else self.frame_padding_mask(sample_mask)
        if not output_hidden_states:
            front, shared = self.front_shared_split
            return shared(front(audio, attention_mask=m), attention_mask=m)
        h = self.conv_subsample(self.mel(audio))
        states = [h]
        for block in self.blocks:
            h = block(h, m)
            states.append(h)
        states[-1] = self.final_norm(h)
        return tuple(states)

    def split(self, n_frontend_layers: int) -> tuple[AudioFrontend, SharedEncoder]:
        """Slice the block stack at K into (frontend, shared) views sharing all tensors."""
        n = len(self.blocks)
        if not 0 <= n_frontend_layers <= n:
            raise ValueError(f"n_frontend_layers must be in [0, {n}], got {n_frontend_layers}")
        blocks = list(self.blocks)
        return (
            AudioFrontend(self.mel, self.conv_subsample, blocks[:n_frontend_layers]),
            SharedEncoder(blocks[n_frontend_layers:], self.final_norm),
        )

    def default_lora_targets(self) -> tuple[str, ...]:
        """Linear-name suffixes a host's LoRA injection should target by default."""
        return ("q_proj", "k_proj", "v_proj", "o_proj")
