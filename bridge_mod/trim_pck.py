"""Rewrite an exported STS2 mod pack so it only contains mod_manifest.json.

Godot's export always adds project.binary and .godot cache files. Loading
those through the game's resource pack overrides the running project and
hangs the client on startup.
"""

import hashlib
import struct
import sys
from pathlib import Path

PACK_MAGIC = b"GDPC"
PACK_VERSION = (3, 4, 5, 1)
FILE_BASE = 112
MANIFEST_NAME = b"mod_manifest.json"


def write_manifest_pack(manifest: bytes, dest: Path) -> None:
    pad = (4 - (len(MANIFEST_NAME) % 4)) % 4
    path_field = MANIFEST_NAME + (b"\x00" * pad)
    content_end = FILE_BASE + len(manifest)
    dir_offset = (content_end + 15) & ~15

    blob = bytearray(dir_offset)
    blob[0:4] = PACK_MAGIC
    struct.pack_into("<IIII", blob, 4, *PACK_VERSION)
    # flags bit 1: file offsets are relative to file_base
    struct.pack_into("<IQQ", blob, 20, 2, FILE_BASE, dir_offset)
    blob[FILE_BASE : FILE_BASE + len(manifest)] = manifest

    directory = struct.pack("<I", 1)
    directory += struct.pack("<I", len(path_field)) + path_field
    directory += struct.pack("<QQ", 0, len(manifest))
    directory += hashlib.md5(manifest).digest()
    directory += struct.pack("<I", 0)
    dest.write_bytes(bytes(blob) + directory)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: trim_pck.py <mod_manifest.json> <pack.pck>")
    manifest = Path(sys.argv[1]).read_bytes()
    dest = Path(sys.argv[2])
    write_manifest_pack(manifest, dest)
    print(f"wrote {dest} ({dest.stat().st_size} bytes, manifest only)")


if __name__ == "__main__":
    main()
