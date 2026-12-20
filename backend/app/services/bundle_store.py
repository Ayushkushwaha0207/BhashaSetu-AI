"""Disk-backed persistence layer for ChapterBundle JSONs and Opus audio blobs."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from app.config import get_settings
from app.schemas import ChapterBundle, ReadingLevel

logger = logging.getLogger("bhashasetu")

SAFE_CHAPTER_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


class BundleStoreError(Exception):
    """Structured exception raised by ``ChapterBundleStore``."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


def sanitize_chapter_id(chapter_id: str) -> str:
    """Validate and return a safe ``chapter_id``, blocking path traversal."""
    if not isinstance(chapter_id, str):
        raise BundleStoreError("INVALID_CHAPTER_ID", "Chapter ID must be a string.")
    trimmed = chapter_id.strip()
    if (
        not trimmed
        or ".." in trimmed
        or "/" in trimmed
        or "\\" in trimmed
        or not SAFE_CHAPTER_ID_RE.fullmatch(trimmed)
    ):
        raise BundleStoreError(
            "INVALID_CHAPTER_ID",
            "Chapter ID contains invalid characters.",
        )
    return trimmed


class ChapterBundleStore:
    """Local cache and disk persistence for compiled ``ChapterBundle`` and ``.opus`` assets."""

    def __init__(
        self,
        bundle_dir: str | Path | None = None,
        audio_dir: str | Path | None = None,
    ) -> None:
        settings = get_settings()
        self.bundle_dir = Path(
            bundle_dir if bundle_dir is not None else settings.BUNDLE_STORE_DIR
        )
        self.audio_dir = Path(
            audio_dir if audio_dir is not None else settings.AUDIO_STORE_DIR
        )
        self._bundles: dict[str, ChapterBundle] = {}

    def save_audio(self, chapter_id: str, audio_bytes: bytes) -> Path:
        """Atomically persist binary ``.opus`` audio for ``chapter_id``."""
        safe_id = sanitize_chapter_id(chapter_id)
        if not audio_bytes:
            raise BundleStoreError("EMPTY_AUDIO", "Cannot store empty audio payload.")

        self.audio_dir.mkdir(parents=True, exist_ok=True)
        target = self.audio_dir / f"{safe_id}.opus"
        tmp_path = self.audio_dir / f".{safe_id}.opus.tmp"
        tmp_path.write_bytes(audio_bytes)
        os.replace(tmp_path, target)
        return target

    def load_audio(self, chapter_id: str) -> bytes:
        """Load persisted binary ``.opus`` audio bytes for ``chapter_id``."""
        safe_id = sanitize_chapter_id(chapter_id)
        target = self.audio_dir / f"{safe_id}.opus"
        if not target.is_file():
            raise BundleStoreError(
                "AUDIO_NOT_FOUND",
                f"Audio asset for chapter '{safe_id}' was not found.",
            )
        return target.read_bytes()

    def save_bundle(self, bundle: ChapterBundle) -> Path:
        """Validate, cache, and atomically persist a ``ChapterBundle`` JSON file."""
        safe_id = sanitize_chapter_id(bundle.chapterId)
        validated = ChapterBundle.model_validate(bundle.model_dump())
        self._bundles[safe_id] = validated

        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        target = self.bundle_dir / f"{safe_id}.bundle.json"
        tmp_path = self.bundle_dir / f".{safe_id}.bundle.json.tmp"
        tmp_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, target)
        return target

    def get_bundle(self, chapter_id: str) -> ChapterBundle | None:
        """Retrieve a ``ChapterBundle`` from memory or disk, or ``None`` if absent."""
        safe_id = sanitize_chapter_id(chapter_id)
        if safe_id in self._bundles:
            return self._bundles[safe_id]

        target = self.bundle_dir / f"{safe_id}.bundle.json"
        if not target.is_file():
            return None

        try:
            bundle = ChapterBundle.model_validate_json(
                target.read_text(encoding="utf-8")
            )
            self._bundles[safe_id] = bundle
            return bundle
        except Exception:
            logger.warning(
                "bundle_store_corrupt_file",
                extra={
                    "event": "bundle_store_corrupt_file",
                    "error_code": "BUNDLE_CORRUPT_FILE",
                },
            )
            return None

    def get_locked_terms(self, chapter_id: str) -> list[str]:
        """Return Latin-locked STEM terms for ``chapter_id`` or an empty list."""
        bundle = self.get_bundle(chapter_id)
        if bundle is None:
            return []
        return [item.term for item in bundle.lockedGlossary]

    def list_bundles(
        self, reading_level: ReadingLevel | None = None
    ) -> list[ChapterBundle]:
        """Return cached and persisted bundles optionally filtered by ``reading_level``."""
        if self.bundle_dir.exists():
            for json_path in sorted(self.bundle_dir.glob("*.bundle.json")):
                stem_id = json_path.name[: -len(".bundle.json")]
                if stem_id not in self._bundles:
                    try:
                        bundle = ChapterBundle.model_validate_json(
                            json_path.read_text(encoding="utf-8")
                        )
                        self._bundles[bundle.chapterId] = bundle
                    except Exception:
                        continue

        items = sorted(self._bundles.values(), key=lambda b: b.chapterId)
        if reading_level is not None:
            items = [b for b in items if b.readingLevel == reading_level]
        return items

    def hydrate_from_disk(self) -> int:
        """Load all persisted ``*.bundle.json`` files into memory on startup."""
        if not self.bundle_dir.exists():
            return 0

        hydrated = 0
        for json_path in sorted(self.bundle_dir.glob("*.bundle.json")):
            try:
                bundle = ChapterBundle.model_validate_json(
                    json_path.read_text(encoding="utf-8")
                )
                safe_id = sanitize_chapter_id(bundle.chapterId)
                self._bundles[safe_id] = bundle
                hydrated += 1
            except Exception:
                logger.warning(
                    "bundle_hydration_skip_corrupt",
                    extra={
                        "event": "bundle_hydration_skip_corrupt",
                        "error_code": "BUNDLE_HYDRATION_CORRUPT",
                    },
                )
        return hydrated


_bundle_store_singleton: ChapterBundleStore | None = None


def get_bundle_store() -> ChapterBundleStore:
    """Return the process-wide ``ChapterBundleStore`` singleton."""
    global _bundle_store_singleton
    if _bundle_store_singleton is None:
        _bundle_store_singleton = ChapterBundleStore()
    return _bundle_store_singleton


def reset_bundle_store() -> None:
    """Reset the ``ChapterBundleStore`` singleton (for isolated test teardown)."""
    global _bundle_store_singleton
    _bundle_store_singleton = None
