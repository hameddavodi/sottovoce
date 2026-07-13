"""VAD package: Silero voice activity detection + speech segmentation (SPEC §4 WP2)."""

from sottovoce.vad.segmenter import SpeechSegmenter
from sottovoce.vad.silero import SileroVAD, default_onnx_path

__all__ = ["SileroVAD", "SpeechSegmenter", "default_onnx_path"]
