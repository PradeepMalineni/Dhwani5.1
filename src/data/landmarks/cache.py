"""Disk-backed cache for landmark sequences."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    sha1 = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            sha1.update(chunk)
    return sha1.hexdigest()


@dataclass
class CacheEntry:
    key: str
    path: Path
    metadata_path: Path

    def load(self) -> np.ndarray:
        return np.load(self.path)

    def load_metadata(self) -> dict:
        if not self.metadata_path.exists():
            return {}
        return json.loads(self.metadata_path.read_text())


class LandmarkCache:
    """Simple filesystem cache keyed by hashed video content."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def key_for_file(self, video_path: Path) -> str:
        return _hash_file(video_path)

    def key_for_bytes(self, data: bytes) -> str:
        return _hash_bytes(data)

    def _paths_for_key(self, key: str) -> CacheEntry:
        npy_path = self.cache_dir / f"{key}.npy"
        meta_path = self.cache_dir / f"{key}.json"
        return CacheEntry(key=key, path=npy_path, metadata_path=meta_path)

    def get(self, key: str) -> Optional[CacheEntry]:
        entry = self._paths_for_key(key)
        if entry.path.exists():
            return entry
        return None

    def put(self, key: str, array: np.ndarray, metadata: Optional[dict] = None) -> CacheEntry:
        entry = self._paths_for_key(key)
        np.save(entry.path, array)
        if metadata is not None:
            entry.metadata_path.write_text(json.dumps(metadata, indent=2))
        return entry

    def resolve_or_extract(
        self,
        video_path: Path,
        extractor_callable,
        force: bool = False,
    ) -> tuple[np.ndarray, CacheEntry]:
        key = self.key_for_file(video_path)
        entry = self.get(key)
        if entry is not None and not force:
            return entry.load(), entry

        array, metadata = extractor_callable()
        entry = self.put(key, array, metadata)
        return array, entry

