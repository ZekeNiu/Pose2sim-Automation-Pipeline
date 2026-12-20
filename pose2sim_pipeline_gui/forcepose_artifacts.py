"""Official ForcePose release identifiers, usable from both Python environments."""

import hashlib
from pathlib import Path


UPSTREAM_COMMIT = "1bfa0c477b00e7e940ab6419fcea121840a342a7"
SOURCE_SHA256 = "0c85af816fe0cab96ed07d10e0eb2e223fc70b09b685289855ea0b82c854ca27"
# Author's link in MichiganCOG/ForcePose README before the university host migration.
ARCHIVE_COMMIT = "c1b46605e5399725328a5efee5903dd525dc20d7"
ARCHIVE_URL = "https://drive.usercontent.google.com/download?id=1kf14T4UrqEO6zCVF6RSg1IEh0bh5-Crw&export=download&confirm=t"
ARCHIVE_SIZE = 230871040
ARCHIVE_SHA256 = "18475448b2c390b29ebf158fdb8ee98f429698a0700153bb0bc5511b3a645fe7"
MODEL_NAME = "2d_81frames_t2.bin"
MODEL_SIZE = 115431137
MODEL_SHA256 = "bc54747614a649c28768391682a77b3a45188045226ddcf429d019bee8e73eb0"


def verify_file(path: Path, size: int, expected: str):
    with path.open("rb") as f:
        if path.stat().st_size == size and hashlib.file_digest(f, "sha256").hexdigest() == expected:
            return
    raise RuntimeError(f"{path.name} 与已核对的官方文件大小或 SHA-256 不符（invalid checkpoint）。")
