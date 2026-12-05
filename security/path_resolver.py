"""Provider-independent smart path resolution and filesystem context for ZETRO."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import os
from pathlib import Path
import re
import threading
from typing import Callable, Iterable

from security.filesystem_index import discover_user_folders
from security.permissions import PermissionErrorDetail, PermissionManager

_NORMALIZE_RE = re.compile(r"[\s_\-]+")
_FILLER_WORDS: frozenset[str] = frozenset({"file", "folder", "directory", "dir", "the", "my"})


def _normalize_token(name: str) -> str:
    return _NORMALIZE_RE.sub("", name.strip().lower())


def _strip_filler_words(name: str) -> str:
    tokens = [t for t in re.split(r"[\s_\-]+", name.strip().lower()) if t and t not in _FILLER_WORDS]
    return "".join(tokens)


@dataclass(frozen=True)
class PathCandidate:
    """Single candidate path discovered by SmartPathResolver."""

    path: Path
    kind: str  # "file" or "dir"
    match_type: str  # "exact", "case_insensitive", "normalized", "stem", "fuzzy", "context"
    confidence: float


@dataclass(frozen=True)
class PathResolutionResult:
    """Structured outcome of SmartPathResolver.resolve()."""

    status: str  # "resolved", "ambiguous", "not_found", "blocked"
    resolved_path: Path | None = None
    candidates: tuple[PathCandidate, ...] = ()
    confidence: float = 0.0
    match_type: str = ""
    reason: str = ""


@dataclass(frozen=True)
class ContextEntry:
    """Verified filesystem item tracked in FilesystemContext."""

    path: Path
    kind: str  # "file" or "dir"
    operation: str
    recorded_at: str


class FilesystemContext:
    """Tracks recently verified files and directories across tasks/turns."""

    def __init__(self, max_items: int = 25) -> None:
        self._lock = threading.Lock()
        self._files: deque[ContextEntry] = deque(maxlen=max_items)
        self._dirs: deque[ContextEntry] = deque(maxlen=max_items)

    def record(self, path: Path, kind: str, operation: str) -> None:
        resolved = Path(path).resolve()
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry = ContextEntry(path=resolved, kind=kind, operation=operation, recorded_at=ts)
        with self._lock:
            target = self._dirs if kind == "dir" else self._files
            # Deduplicate keeping most recent at the end
            filtered = [e for e in target if e.path != resolved]
            filtered.append(entry)
            target.clear()
            target.extend(filtered)

    @property
    def last_file(self) -> ContextEntry | None:
        with self._lock:
            return self._files[-1] if self._files else None

    @property
    def last_directory(self) -> ContextEntry | None:
        with self._lock:
            return self._dirs[-1] if self._dirs else None

    def recent_files(self, limit: int = 5) -> list[ContextEntry]:
        with self._lock:
            return list(self._files)[-max(1, limit) :][::-1]

    def recent_directories(self, limit: int = 5) -> list[ContextEntry]:
        with self._lock:
            return list(self._dirs)[-max(1, limit) :][::-1]

    def describe_for_prompt(self) -> str:
        lines: list[str] = []
        lf = self.last_file
        ld = self.last_directory
        if ld is not None and ld.path.is_dir():
            lines.append(f"- Last verified folder ({ld.operation}): {ld.path}")
        if lf is not None and lf.path.is_file():
            lines.append(f"- Last verified file ({lf.operation}): {lf.path}")
        return "\n".join(lines)

    def resolve_reference(
        self,
        text: str,
        expected_kind: str,
        permission_manager: PermissionManager,
    ) -> Path | None:
        """Resolve contextual phrases like 'the previous file' or 'the folder I created earlier'."""
        low = (text or "").strip().lower()
        if not low:
            return None

        file_markers = (
            "previous file",
            "same file",
            "that file",
            "last file",
            "file we edited",
            "file i created",
            "the file",
        )
        dir_markers = (
            "previous folder",
            "same folder",
            "that folder",
            "last folder",
            "folder i created",
            "previous directory",
            "that directory",
        )

        entry: ContextEntry | None = None
        if expected_kind in ("file", "any") and any(m in low for m in file_markers):
            entry = self.last_file
        elif expected_kind in ("dir", "any") and any(m in low for m in dir_markers):
            entry = self.last_directory

        if entry is None:
            return None
        try:
            validated = permission_manager.validate_path(str(entry.path))
        except PermissionErrorDetail:
            return None

        if entry.kind == "dir" and validated.is_dir():
            return validated
        if entry.kind == "file" and validated.is_file():
            return validated
        return None


class SmartPathResolver:
    """Resolves existing files and directories safely with fuzzy & normalized matching."""

    def __init__(
        self,
        permission_manager: PermissionManager,
        user_folders_fn: Callable[[], dict[str, Path]] = discover_user_folders,
        fuzzy_threshold: float = 0.72,
    ) -> None:
        self._permissions = permission_manager
        self._user_folders_fn = user_folders_fn
        self._fuzzy_threshold = fuzzy_threshold

    def _anchor_known_folder(self, raw_path: str) -> Path | None:
        """Map portable prefixes like 'Downloads/...' or 'Users/Downloads/...' dynamically."""
        cleaned = raw_path.strip().replace("\\", "/")
        parts = [p for p in cleaned.split("/") if p]
        if not parts:
            return None

        folders = self._user_folders_fn()
        folder_by_lower = {k.lower(): v for k, v in folders.items()}

        first_low = parts[0].lower()
        if first_low in folder_by_lower:
            base = folder_by_lower[first_low]
            return base.joinpath(*parts[1:]) if len(parts) > 1 else base

        if len(parts) >= 2 and first_low == "users" and parts[1].lower() in folder_by_lower:
            base = folder_by_lower[parts[1].lower()]
            return base.joinpath(*parts[2:]) if len(parts) > 2 else base

        return None

    @staticmethod
    def _score_entry(
        query_seg: str,
        entry_name: str,
        is_dir: bool,
        expected_kind: str,
    ) -> tuple[str, float] | None:
        """Score a single directory entry against `query_seg`."""
        if expected_kind == "dir" and not is_dir:
            return None
        if expected_kind == "file" and is_dir:
            return None

        q = query_seg.strip()
        if not q:
            return None

        # 1. Exact match
        if entry_name == q:
            return ("exact", 1.0)

        # 2. Exact filename/stem match (when query omitted extension)
        entry_stem = Path(entry_name).stem if not is_dir else entry_name
        if not is_dir and "." not in q and entry_stem == q:
            return ("stem", 0.97)

        # 3. Case-insensitive match
        if entry_name.lower() == q.lower():
            return ("case_insensitive", 0.95)
        if not is_dir and "." not in q and entry_stem.lower() == q.lower():
            return ("case_insensitive", 0.93)

        # 4. Normalized match ignoring spaces, underscores, hyphens
        q_norm = _normalize_token(q)
        e_norm = _normalize_token(entry_name)
        s_norm = _normalize_token(entry_stem)
        if q_norm and e_norm == q_norm:
            return ("normalized", 0.91)
        if not is_dir and "." not in q and q_norm and s_norm == q_norm:
            return ("normalized", 0.89)

        # Also strip filler words like "test file" -> "test"
        q_stripped = _strip_filler_words(q)
        if not is_dir and q_stripped and s_norm == q_stripped:
            return ("normalized", 0.86)
        if is_dir and q_stripped and e_norm == q_stripped:
            return ("normalized", 0.86)

        # Partial folder/file containment (e.g. "Zetro Ollama" -> "ZETRO_Ollama_Test")
        if len(q_norm) >= 4 and q_norm in e_norm:
            ratio = len(q_norm) / max(1, len(e_norm))
            return ("partial", round(0.76 + 0.12 * ratio, 3))

        # 5. Fuzzy spelling match
        target_for_fuzzy = s_norm if (not is_dir and "." not in q) else e_norm
        if q_norm and target_for_fuzzy:
            sim = SequenceMatcher(None, q_norm, target_for_fuzzy).ratio()
            if sim >= 0.72:
                return ("fuzzy", round(sim * 0.85, 3))

        return None

    def _list_children_safe(self, parent: Path) -> list[tuple[str, bool]]:
        items: list[tuple[str, bool]] = []
        try:
            with os.scandir(parent) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        items.append((entry.name, entry.is_dir(follow_symlinks=False)))
                    except OSError:
                        continue
        except OSError:
            return []
        return items

    def _resolve_segments(
        self,
        anchor: Path,
        segments: tuple[str, ...],
        expected_kind: str,
    ) -> list[PathCandidate]:
        """Walk directory segments from `anchor`, expanding matching candidates."""
        if not segments:
            kind = "dir" if anchor.is_dir() else "file"
            if expected_kind in ("any", kind) and anchor.exists():
                return [PathCandidate(path=anchor, kind=kind, match_type="exact", confidence=1.0)]
            return []

        frontier: list[tuple[Path, str, float]] = [(anchor, "exact", 1.0)]
        for idx, seg in enumerate(segments):
            is_last = idx == len(segments) - 1
            seg_kind = expected_kind if is_last else "dir"
            next_frontier: list[tuple[Path, str, float]] = []

            for cur_dir, prev_type, prev_conf in frontier:
                if not cur_dir.is_dir():
                    continue
                children = self._list_children_safe(cur_dir)
                scored: list[tuple[Path, str, float]] = []
                for name, is_dir in children:
                    res = self._score_entry(seg, name, is_dir=is_dir, expected_kind=seg_kind)
                    if res is None:
                        continue
                    mtype, conf = res
                    if conf < self._fuzzy_threshold and mtype == "fuzzy":
                        continue
                    combined_conf = round(min(prev_conf, conf), 3)
                    scored.append((cur_dir / name, mtype, combined_conf))

                # Keep exact/case_insensitive/normalized over weak fuzzy if present
                if any(c >= 0.88 for _, _, c in scored):
                    scored = [s for s in scored if s[2] >= 0.85]
                next_frontier.extend(scored)

            if not next_frontier:
                return []
            # Dedupe by resolved path keeping highest confidence
            best_by_path: dict[Path, tuple[str, float]] = {}
            for p, mt, cf in next_frontier:
                rp = p.resolve()
                if rp not in best_by_path or cf > best_by_path[rp][1]:
                    best_by_path[rp] = (mt, cf)
            frontier = [(p, mt, cf) for p, (mt, cf) in best_by_path.items()]

        results: list[PathCandidate] = []
        for p, mt, cf in frontier:
            if not p.exists():
                continue
            kind = "dir" if p.is_dir() else "file"
            if expected_kind != "any" and kind != expected_kind:
                continue
            results.append(PathCandidate(path=p, kind=kind, match_type=mt, confidence=cf))

        results.sort(key=lambda c: (-c.confidence, str(c.path).lower()))
        return results

    def _validate_candidates(self, candidates: Iterable[PathCandidate]) -> list[PathCandidate]:
        valid: list[PathCandidate] = []
        for cand in candidates:
            try:
                resolved = self._permissions.validate_path(str(cand.path))
                valid.append(
                    PathCandidate(
                        path=resolved,
                        kind=cand.kind,
                        match_type=cand.match_type,
                        confidence=cand.confidence,
                    )
                )
            except PermissionErrorDetail:
                continue
        return valid

    def resolve_existing(
        self,
        raw_path: str,
        expected_kind: str = "any",
        hint_text: str = "",
    ) -> PathResolutionResult:
        """Resolve an existing file or directory safely, detecting ambiguity."""
        if not raw_path or not raw_path.strip():
            return PathResolutionResult(status="not_found", reason="Path cannot be empty.")

        # 0. Check portable known-folder prefix (e.g. Downloads/...)
        anchored = self._anchor_known_folder(raw_path)
        candidate_input = str(anchored) if anchored is not None else raw_path.strip()

        # 1. Try literal PermissionManager validation first
        try:
            literal = self._permissions.validate_path(candidate_input)
        except PermissionErrorDetail as exc:
            # Do NOT bypass protected paths, symlinks, or allowlist blocks
            return PathResolutionResult(status="blocked", reason=str(exc))

        if literal.exists():
            actual_kind = "dir" if literal.is_dir() else "file"
            if expected_kind == "any" or actual_kind == expected_kind:
                return PathResolutionResult(
                    status="resolved",
                    resolved_path=literal,
                    candidates=(
                        PathCandidate(
                            path=literal,
                            kind=actual_kind,
                            match_type="exact",
                            confidence=1.0,
                        ),
                    ),
                    confidence=1.0,
                    match_type="exact",
                    reason="Exact path match.",
                )

        # 2. Find deepest existing ancestor to walk segments from
        p = literal
        tail_rev: list[str] = []
        while not p.exists():
            if p.parent == p:
                break
            tail_rev.append(p.name)
            p = p.parent

        if not p.exists():
            return PathResolutionResult(
                status="not_found",
                reason=f"No existing base directory found for '{raw_path}'.",
            )

        segments = tuple(reversed(tail_rev))
        raw_candidates = self._resolve_segments(p, segments, expected_kind=expected_kind)

        # 3. Special recovery: AI merged folder + ".txt" (e.g. "Downloads/Zetro Ollama test.txt")
        #    when "Zetro Ollama test" is actually an existing directory containing the target file.
        if not raw_candidates and expected_kind == "file" and len(segments) == 1:
            stem_only = Path(segments[0]).stem
            if stem_only and stem_only != segments[0]:
                dir_cands = self._resolve_segments(p, (stem_only,), expected_kind="dir")
                if len(dir_cands) == 1:
                    matched_dir = dir_cands[0].path
                    children = self._list_children_safe(matched_dir)
                    file_children = [matched_dir / name for name, is_d in children if not is_d]
                    if hint_text:
                        hint_cands: list[PathCandidate] = []
                        for tok in re.findall(r"[A-Za-z0-9_.\-]+", hint_text):
                            for fc in file_children:
                                sc = self._score_entry(tok, fc.name, is_dir=False, expected_kind="file")
                                if sc is not None and sc[1] >= 0.85:
                                    hint_cands.append(
                                        PathCandidate(
                                            path=fc,
                                            kind="file",
                                            match_type=sc[0],
                                            confidence=round(min(dir_cands[0].confidence, sc[1]), 3),
                                        )
                                    )
                        if hint_cands:
                            best_map: dict[Path, PathCandidate] = {}
                            for hc in hint_cands:
                                if hc.path not in best_map or hc.confidence > best_map[hc.path].confidence:
                                    best_map[hc.path] = hc
                            raw_candidates = sorted(
                                best_map.values(),
                                key=lambda c: (-c.confidence, str(c.path).lower()),
                            )
                    if not raw_candidates and len(file_children) == 1:
                        raw_candidates = [
                            PathCandidate(
                                path=file_children[0],
                                kind="file",
                                match_type="normalized",
                                confidence=round(dir_cands[0].confidence * 0.9, 3),
                            )
                        ]

        validated = self._validate_candidates(raw_candidates)
        if not validated:
            return PathResolutionResult(
                status="not_found",
                reason=f"Could not find a matching {'directory' if expected_kind == 'dir' else 'file'} for '{raw_path}'.",
            )

        if len(validated) == 1:
            only = validated[0]
            return PathResolutionResult(
                status="resolved",
                resolved_path=only.path,
                candidates=(only,),
                confidence=only.confidence,
                match_type=only.match_type,
                reason=f"Resolved via {only.match_type} match (confidence={only.confidence:.2f}).",
            )

        # Multiple candidates: only auto-resolve if top is exact and strictly higher than #2
        top, second = validated[0], validated[1]
        if top.confidence >= 0.98 and (top.confidence - second.confidence) >= 0.10:
            return PathResolutionResult(
                status="resolved",
                resolved_path=top.path,
                candidates=tuple(validated),
                confidence=top.confidence,
                match_type=top.match_type,
                reason=f"Unique high-confidence match ({top.match_type}).",
            )

        return PathResolutionResult(
            status="ambiguous",
            candidates=tuple(validated[:10]),
            confidence=top.confidence,
            match_type="ambiguous",
            reason=f"Multiple matching targets found for '{raw_path}'.",
        )

    def resolve_parent_for_creation(self, raw_path: str) -> PathResolutionResult:
        """Resolve an intended parent directory for creating a new file or folder."""
        if not raw_path or not raw_path.strip():
            return PathResolutionResult(status="not_found", reason="Path cannot be empty.")

        anchored = self._anchor_known_folder(raw_path)
        candidate_input = str(anchored) if anchored is not None else raw_path.strip()

        try:
            literal = self._permissions.validate_path(candidate_input)
        except PermissionErrorDetail as exc:
            return PathResolutionResult(status="blocked", reason=str(exc))

        if literal.parent.is_dir():
            return PathResolutionResult(
                status="resolved",
                resolved_path=literal,
                confidence=1.0,
                match_type="exact",
                reason="Exact parent directory exists.",
            )

        parent_res = self.resolve_existing(str(literal.parent), expected_kind="dir")
        if parent_res.status == "resolved" and parent_res.resolved_path is not None:
            combined = parent_res.resolved_path / literal.name
            try:
                validated = self._permissions.validate_path(str(combined))
            except PermissionErrorDetail as exc:
                return PathResolutionResult(status="blocked", reason=str(exc))
            return PathResolutionResult(
                status="resolved",
                resolved_path=validated,
                confidence=parent_res.confidence,
                match_type=parent_res.match_type,
                reason=f"Resolved parent directory via {parent_res.match_type} match.",
            )
        return parent_res
