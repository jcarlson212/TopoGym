"""MP4 encoding for video features (the ``[video]`` extra, PyAV).

Split out of :mod:`topogym.canonical.export`, which re-exports these names.
"""

from __future__ import annotations

import contextlib
import os
import pathlib

import numpy as np

__all__ = ["AUTO_VIDEO_CODECS"]


@contextlib.contextmanager
def _quiet_stderr(enabled: bool = True):
    """Silence writes to file descriptor 2 -- where native encoders such
    as SVT-AV1 print, below Python's sys.stderr."""
    if not enabled:
        yield
        return
    try:
        saved = os.dup(2)
    except OSError:  # no fd 2 (embedded interpreters)
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


#: Tried in order by video_codec="auto".
AUTO_VIDEO_CODECS = ("libsvtav1", "h264", "mpeg4")


def _available_codec(av, name: str) -> bool:
    try:
        av.codec.Codec(name, "w")
        return True
    except Exception:  # not built into this PyAV
        return False


def _encode_mp4(path: pathlib.Path, frames: list, fps: int, *,
                codec: str = "auto", options: dict | None = None,
                quiet: bool = True) -> str:
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "video=True needs PyAV: pip install 'topogym[video]'") from exc
    if codec == "auto":
        codec = next((c for c in AUTO_VIDEO_CODECS
                      if _available_codec(av, c)), None)
        if codec is None:
            raise RuntimeError(f"none of {AUTO_VIDEO_CODECS} is available "
                               "in this PyAV build")
    elif not _available_codec(av, codec):
        raise ValueError(f"video codec {codec!r} is not available in this "
                         "PyAV build")
    with _quiet_stderr(quiet), av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=fps,
                                options={k: str(v) for k, v in
                                         (options or {}).items()})
        h, w, _ = frames[0].shape
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv420p"
        for img in frames:
            frame = av.VideoFrame.from_ndarray(np.asarray(img, np.uint8),
                                               format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return codec
