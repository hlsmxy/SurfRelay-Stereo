"""Release checkpoint identities and offline integrity checks."""

import hashlib
from pathlib import Path

SEEDS = (20261027, 20261028, 20261029)
MODELS = ("surfrelay", "surfrelay-f")
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def verified_weight(path):
    manifest = (path.parent / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    checksums = {name: digest for digest, name in (line.split() for line in manifest)}
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksums.get(path.name):
            raise ValueError(f"Checkpoint checksum differs for {path.name}")
    return path
