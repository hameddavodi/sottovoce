"""Audio capture package: ffmpeg/avfoundation device discovery and PCM capture."""

from sottovoce.audio.capture import AudioCapture
from sottovoce.audio.devices import find_ffmpeg, list_audio_devices, parse_device_listing

__all__ = [
    "AudioCapture",
    "find_ffmpeg",
    "list_audio_devices",
    "parse_device_listing",
]
