"""Minimal 24-bit uncompressed Targa writer.

Dominions requires the map image in .tga, "at least 256x256 pixels large and saved in 24 or 32
bit color" (Map Making Manual, ch. The Map Image File). It also warns that a stray alpha
channel makes the engine render the map as transparent -- so this writes 24-bit with no alpha
at all rather than 32-bit, removing the failure mode instead of configuring around it.

Written by hand because the alternative is a Pillow dependency for ~30 lines of header.
"""
from __future__ import annotations

import struct
from pathlib import Path

# The engine's rule, verbatim from the manual: "Provinces are defined by white pixels
# (RGB value 255, 255, 255). Each single white pixel is considered a separate province."
# Anything else that merely LOOKS white must be off-white, or it silently becomes a province.
PROVINCE_WHITE = (255, 255, 255)
SAFE_NEAR_WHITE = (253, 253, 253)   # the manual's own suggested substitute


def write_tga(path: Path, width: int, height: int,
              pixels: dict[tuple[int, int], tuple[int, int, int]],
              background: tuple[int, int, int] = (40, 60, 40)) -> None:
    """Write a 24-bit uncompressed TGA, `pixels` overriding the background at (x, y).

    Coordinates are top-left origin, matching how #pb and the map editor talk about the image.
    The TGA is written top-down (bit 5 of the descriptor) so no row flipping is needed.
    """
    if width < 256 or height < 256:
        raise ValueError(
            f"map image must be at least 256x256 (manual: The Map Image File); got {width}x{height}"
        )
    header = struct.pack(
        "<BBBHHBHHHHBB",
        0,          # id length
        0,          # no colour map
        2,          # uncompressed true-colour
        0, 0, 0,    # colour map spec (unused)
        0, 0,       # x, y origin
        width, height,
        24,         # bits per pixel — 24 means NO alpha channel to misconfigure
        0b00100000,  # top-down, 0 alpha bits
    )
    row_bg = bytes((background[2], background[1], background[0])) * width
    rows = []
    for y in range(height):
        if not any(py == y for (_, py) in pixels):
            rows.append(row_bg)
            continue
        row = bytearray(row_bg)
        for (px, py), rgb in pixels.items():
            if py == y:
                row[px * 3: px * 3 + 3] = bytes((rgb[2], rgb[1], rgb[0]))  # TGA is BGR
        rows.append(bytes(row))
    path.write_bytes(header + b"".join(rows))
