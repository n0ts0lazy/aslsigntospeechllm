"""Generate a tiny synthetic video without downloading data or models."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def generate_fixture(path: str | Path, *, width: int = 320, height: int = 180, frames: int = 12) -> Path:
    """Create a short moving-shapes MP4 suitable for mock-path tests."""
    output = Path(path)
    if width <= 0 or height <= 0 or frames <= 0:
        raise ValueError("width, height, and frames must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(output), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        for index in range(frames):
            image = np.full((height, width, 3), 32, dtype=np.uint8)
            size = max(12, min(width, height) // 5)
            x = int((width - size) * index / max(1, frames - 1))
            y = int((height - size) * (frames - 1 - index) / max(1, frames - 1))
            image[y : y + size, x : x + size] = (70, 190, 255)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic Sign2Speech fixture video.")
    parser.add_argument("output", help="Destination MP4 path")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args(argv)
    print(generate_fixture(args.output, width=args.width, height=args.height, frames=args.frames))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
