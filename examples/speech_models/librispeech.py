"""LibriSpeech utterances for calibration and word error rate, downloaded when they are missing.

``dev-clean`` and ``test-clean`` (https://www.openslr.org/12, CC BY 4.0) have no speaker in
common, so one can calibrate what the other evaluates. Each archive is checked against its
SHA-256 and unpacked once, below ``~/.cache/depth_pruning/LibriSpeech``.
"""
from __future__ import annotations

import hashlib
import random
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "https://www.openslr.org/resources/12"
ARCHIVES = {  # split: (SHA-256, megabytes)
    "dev-clean": ("76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3", 338),
    "test-clean": ("39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23", 347),
}
CACHE = Path.home() / ".cache" / "depth_pruning" / "LibriSpeech"

Utterance = tuple[Path, str]
"""An audio file (FLAC, 16 kHz) and its transcript in capitals."""


def fetch(split: str) -> Path:
    """The folder of *split*, downloaded first when it is missing."""
    folder, (checksum, megabytes) = CACHE / split, ARCHIVES[split]
    if folder.is_dir():
        return folder
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as scratch:
        archive = Path(scratch) / f"{split}.tar.gz"
        print(f"Downloading {URL}/{archive.name} ({megabytes} MB)", flush=True)
        urllib.request.urlretrieve(f"{URL}/{archive.name}", archive)
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise RuntimeError(f"{URL}/{archive.name} is not the archive this example was written for")
        with tarfile.open(archive) as tar:  # Python 3.10.12 and 3.11.4 brought the filter
            tar.extractall(scratch, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        (Path(scratch) / "LibriSpeech" / split).rename(folder)
    return folder


def utterances(split: str, count: int, *, seconds: tuple[float, float] = (6, 10), seed: int = 1234) -> list[Utterance]:
    """*count* random utterances of *split* that last between the two *seconds*."""
    import soundfile

    shortest, longest = seconds
    found = []
    for transcripts in sorted(fetch(split).rglob("*.trans.txt")):
        for line in transcripts.read_text().splitlines():
            name, text = line.split(" ", 1)
            path = transcripts.parent / f"{name}.flac"
            if shortest <= soundfile.info(path).duration <= longest:
                found.append((path, text))
    if len(found) < count:
        raise ValueError(f"{split} has {len(found)} utterances of {shortest} to {longest} seconds, not {count}")
    random.Random(seed).shuffle(found)
    return found[:count]
