"""BestRQ_Music: a small, fully-trainable Conformer audio encoder for music transcription.

Public API, one entry point per concern:

    BestRQMusicConfig / from_preset / ENCODER_PRESETS   configure
    BestRQMusicEncoder                                  the model

The package holds the network only. BEST-RQ masked prediction (the frozen quantizer, the
prediction layer, masking and the loss) lives in the host (UMT: src/audio_encoder.py and
src/loss.py), which pretrains this encoder through `mel_features` / `encode_features`.
"""

from .config import ENCODER_PRESETS, BestRQMusicConfig, from_preset
from .encoder import BestRQMusicEncoder

__all__ = [
    "BestRQMusicConfig",
    "ENCODER_PRESETS",
    "from_preset",
    "BestRQMusicEncoder",
]
