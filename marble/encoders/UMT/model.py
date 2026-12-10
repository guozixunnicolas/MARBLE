# marble/encoders/UMT/model.py
"""UMT audio encoder (BEST-RQ Conformer) for MARBLE: frozen, every layer exposed.

`pre_trained_folder` holds `config.json` (`encoder_config`: the BestRQMusicConfig fields) and
`model.safetensors` (the encoder's weights). The network code in `bestrq_music/` is an unmodified copy
of the encoder package the model was trained with.
"""

import json
import os

import torch
from safetensors.torch import load_file

from marble.core.base_encoder import BaseEncoder
from marble.encoders.UMT.bestrq_music import BestRQMusicConfig, BestRQMusicEncoder


class UMT_Encoder(BaseEncoder):
    """Frozen UMT audio encoder; audio is cut into training-length windows that are encoded independently."""

    NAME = "UMT"
    SAMPLING_RATE = 24000
    TOKEN_RATE = 50
    NUM_FEATURES = 384
    N_TRANSFORMER_LAYERS = 24

    def __init__(self, pre_trained_folder: str, window_seconds: float = 10.0) -> None:
        """
        Build the encoder from an exported folder.
        Input:
            pre_trained_folder: str - folder with config.json and model.safetensors
            window_seconds: float - window length; 10 s is the training chunk length
        """
        super().__init__()
        with open(os.path.join(pre_trained_folder, "config.json")) as f:
            config = json.load(f)
        cfg = BestRQMusicConfig(**config["encoder_config"])
        self.model = BestRQMusicEncoder(cfg)
        self.model.load_state_dict(load_file(os.path.join(pre_trained_folder, "model.safetensors")), strict=True)
        print(f"UMT_Encoder: loaded {pre_trained_folder} ({config.get('source', {})})")

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.samples_per_frame = cfg.samples_per_frame
        self.window = int(window_seconds * cfg.sample_rate)

    def forward(self, x: torch.Tensor, input_len: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """
        Encode the audio in consecutive windows and join each layer's outputs along time.
        Input:
            x: [B, T] or [B, 1, T] float - mono audio at 24 kHz, in [-1, 1]
            input_len: unused (MARBLE clips are padded to a fixed length)
        Output:
            L + 1 tensors [B, t, H], t = T // 480 frames: index 0 is the conv subsampler, 1..L the
            Conformer blocks, block L after the final norm (the representation the transcription decoder reads).
            L = 24 blocks, H = 384 for the 83M encoder.
            The last window may be shorter; one under 1024 samples (~43 ms) fails in the mel's reflection padding.
        Example:
            T = 30 s:   windows [10, 10, 10] s      -> 25 x [B, 1500, 384]
            T = 15 s:   windows [10, 5] s           -> 25 x [B, 750, 384]
            T = 30.2 s: windows [10, 10, 10, 0.2] s -> 25 x [B, 1510, 384]   (GTZAN genre clips)
        """
        # t = number of frames, s = samples per frame (480), W = window length in samples (240000 for 10 s),
        # n = number of windows.
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)                                        # [B, T]
        n_frames = x.shape[1] // self.samples_per_frame             # t = T // s
        x = x[:, : n_frames * self.samples_per_frame]               # [B, t * s]: drop a partial frame, if any

        # Cut into windows of window_seconds 
        windows = x.split(self.window, dim=1)                       # n x [B, T_i], T_i <= W, sum of T_i = t * s

        # Encode each window on its own.
        per_window = [self.model(w, output_hidden_states=True) for w in windows]   # n x (L + 1 x [B, T_i // s, H])
        # Regroup by layer and join the windows along time.
        return tuple(torch.cat(layer, dim=1) for layer in zip(*per_window))         # L + 1 x [B, t, H]
