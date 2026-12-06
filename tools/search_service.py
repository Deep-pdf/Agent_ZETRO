"""Smart, ranked, staged filesystem search engine for ZETRO."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import fnmatch
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable, Sequence

from security.filesystem_index import DriveStatus, discover_user_folders
from security.permissions import PermissionErrorDetail, PermissionManager

SEARCHABLE_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".py",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".csv",
        ".log",
        ".html",
        ".css",
        ".js",
        ".ts",
        ".example",
    }
)

_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "$recycle.bin",
        "system volume information",
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
    }
)

_SECRET_NAME_TOKENS: tuple[str, ...] = (
    ".env",
    "id_rsa",
    "id_ed25519",
    "credentials",
    "secret",
    "token",
    "password",
)

_SECRET_EXTENSIONS: frozenset[str] = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx"})

_TYPE_HINT_EXTS: dict[str, str] = {
    "text": ".txt",
    "python": ".py",
    "markdown": ".md",
    "json": ".json",
    "yaml": ".yaml",
    "csv": ".csv",
    "log": ".log",
    "pdf": ".pdf",
    "word": ".docx",
}

_NORMALIZE_RE = re.compile(r"[\s_\-]+")


def _normalize_token(name: str) -> str:
    return _NORMALIZE_RE.sub("", name.strip().lower())


@dataclass(frozen=True)
class SearchQuery:
    """Structured search query extracted from natural language or tool args."""

    filename: str = ""
    extension: str = ""
    file_type: str = ""
    location: str = ""
    content_query: str = ""
    exact_only: bool = False
    search_kind: str = "name"  # "name", "extension", "content"


@dataclass(frozen=True)
class SearchMatchItem:
    """Structured single search hit with ranking and file metadata."""

    filename: str
    path: str
    extension: str
    size_bytes: int
    modified_iso: str
    match_type: str
    confidence: float
    rank: int

    def to_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "path": self.path,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "modified_iso": self.modified_iso,
            "match_type": self.match_type,
            "confidence": self.confidence,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class SearchResultSummary:
    """Bounded result from an incremental filesystem search."""

    matches: tuple[str, ...]
    items: tuple[SearchMatchItem, ...] = ()
    directories_scanned: int = 0
    files_scanned: int = 0
    inaccessible_skipped: int = 0
    skipped_locations: tuple[str, ...] = ()
    cancelled: bool = False
    truncated: bool = False
    incomplete_search: bool = False
    roots_searched: tuple[str, ...] = ()
    query: SearchQuery | None = None


def parse_search_query(raw_text: str) -> SearchQuery:
    """Extract filename, extension, type hint, location, and content intent cleanly."""
    text = (raw_text or "").strip()
    low = text.lower()

    # 1. Detect content search explicitly ("containing ...", "with the word ...")
    content_match = re.search(
        r"\b(?:containing|contains|with)\s+(?:(?:the\s+)?(?:word|text|phrase|string)\s+)?['\"]?([^'\"\n,]+)['\"]?",
        text,
        re.IGNORECASE,
    )
    if content_match:
        return SearchQuery(
            content_query=content_match.group(1).strip().rstrip(".?!"),
            search_kind="content",
        )

    # 2. Extract location hint ("in Downloads", "inside Documents", "search Downloads for ...")
    location = ""
    loc_patterns = (
        r"\bsearch\s+(downloads|desktop|documents|pictures|music|videos)\s+for\b",
        r"\b(?:in|inside|from|under)\s+(?:my\s+)?(downloads|desktop|documents|pictures|music|videos)(?:\s+folder|\s+directory)?\b",
    )
    cleaned = text
    for pat in loc_patterns:
        m = re.search(pat, cleaned, re.IGNORECASE)
        if m:
            location = m.group(1).strip().capitalize()
            cleaned = (cleaned[: m.start()] + " " + cleaned[m.end() :]).strip()
            break

    # 3. Detect file type hints without letting them leak into filename
    file_type = ""
    for kw in _TYPE_HINT_EXTS:
        if re.search(rf"\b{kw}\b", cleaned, re.IGNORECASE):
            file_type = kw
            break

    # 4. Strip conversational & type-filler prefixes/phrases
    cleaned = re.sub(
        r"^(?:please\s+)?(?:can\s+you\s+)?(?:find|locate|search|look\s+for|get|show)\s+(?:me\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"\b(?:the\s+|a\s+|an\s+|my\s+)?(?:(?:text|python|markdown|json|yaml|csv|log|pdf|word)\s+)?(?:file|script|document|folder|directory)\s*(?:called|named)?\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Remove leftover standalone type words (e.g. "Find me a text deep.txt")
    cleaned = re.sub(
        r"\b(?:text|python|markdown|word|pdf)\b(?=\s+[A-Za-z0-9_.\-]+)",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\b(?:called|named|for)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:the|a|an|my)\s+", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'.,?!")

    # 5. Extract extension if explicitly supplied
    ext = ""
    if "." in cleaned and not cleaned.startswith("."):
        ext = Path(cleaned).suffix.lower()
    elif cleaned.startswith(".") and len(cleaned) <= 8:
        return SearchQuery(
            extension=cleaned.lower(),
            file_type=file_type,
            location=location,
            search_kind="extension",
        )

    return SearchQuery(
        filename=cleaned,
        extension=ext,
        file_type=file_type,
        location=location,
        search_kind="name",
    )


def _is_sensitive_filename(path: Path) -> bool:
    low = path.name.lower()
    if path.suffix.lower() in _SECRET_EXTENSIONS:
        return True
    if low == ".env" or (low.startswith(".env.") and low != ".env.example"):
        return True
    return any(tok in low for tok in _SECRET_NAME_TOKENS) and path.suffix.lower() in {
        ".json",
        ".ini",
        ".yaml",
        ".yml",
        ".txt",
        ".conf",
        ".cfg",
        "",
    }


def _parse_extensions(extensions: str | Sequence[str] | None) -> frozenset[str]:
    if not extensions:
        return frozenset()
    if isinstance(extensions, str):
        raw_items = [part.strip() for part in extensions.split(",")]
    else:
        raw_items = [str(part).strip() for part in extensions]
    normalized: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        ext = item.lower() if item.startswith(".") else f".{item.lower()}"
        normalized.add(ext)
    return frozenset(normalized)


def _score_filename_match(
    query_name: str,
    entry_name: str,
    explicit_ext: str = "",
    exact_only: bool = False,
) -> tuple[str, float] | None:
    """Rank filename match according to hierarchy A..G."""
    q = query_name.strip()
    if not q or q == "*":
        return ("wildcard", 0.5)

    # Glob wildcard pattern support (e.g. *.txt, *report*)
    if any(ch in q for ch in ("*", "?")):
        if fnmatch.fnmatch(entry_name.lower(), q.lower()):
            return ("glob", 0.90)
        return None

    e_stem = Path(entry_name).stem
    q_stem = Path(q).stem if explicit_ext else q
    e_ext = Path(entry_name).suffix.lower()

    # A. Exact full filename match
    if entry_name == q:
        return ("exact_filename", 1.00)

    # B. Exact filename without extension
    if not explicit_ext and e_stem == q:
        return ("exact_stem", 0.96)

    # C. Case-insensitive match
    if entry_name.lower() == q.lower():
        return ("case_insensitive", 0.94)
    if not explicit_ext and e_stem.lower() == q.lower():
        return ("case_insensitive_stem", 0.92)

    if exact_only:
        return None

    # D. Normalized match (spaces, underscores, hyphens)
    q_norm = _normalize_token(q_stem if explicit_ext else q)
    e_norm_full = _normalize_token(entry_name)
    e_norm_stem = _normalize_token(e_stem)
    if q_norm and (e_norm_full == _normalize_token(q) or e_norm_stem == q_norm):
        bonus = 0.02 if (explicit_ext and e_ext == explicit_ext) else 0.0
        return ("normalized", round(0.88 + bonus, 3))

    # E. Prefix match
    if len(q_norm) >= 2 and e_norm_stem.startswith(q_norm):
        bonus = 0.02 if (explicit_ext and e_ext == explicit_ext) else 0.0
        return ("prefix", round(0.83 + bonus, 3))

    # F. Partial filename match
    if len(q_norm) >= 3 and q_norm in e_norm_stem:
        bonus = 0.02 if (explicit_ext and e_ext == explicit_ext) else 0.0
        return ("partial", round(0.77 + bonus, 3))

    # G. Fuzzy similarity match
    if q_norm and e_norm_stem:
        sim = SequenceMatcher(None, q_norm, e_norm_stem).ratio()
        if sim >= 0.72:
            bonus = 0.02 if (explicit_ext and e_ext == explicit_ext) else 0.0
            return ("fuzzy", round(sim * 0.72 + bonus, 3))

    return None


class _SearchIndexCache:
    """Lightweight TTL cache of directory entries invalidated on ZETRO file mutations."""

    def __init__(self, ttl_seconds: float = 15.0) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._dirs: dict[Path, tuple[float, tuple[tuple[str, str, bool], ...]]] = {}

    def get_entries(self, dir_path: Path) -> tuple[tuple[str, str, bool], ...] | None:
        now = time.monotonic()
        with self._lock:
            item = self._dirs.get(dir_path)
            if item is None:
                return None
            ts, entries = item
            if (now - ts) > self._ttl:
                self._dirs.pop(dir_path, None)
                return None
            return entries

    def put_entries(self, dir_path: Path, entries: tuple[tuple[str, str, bool], ...]) -> None:
        with self._lock:
            if len(self._dirs) > 2000:
                self._dirs.clear()
            self._dirs[dir_path] = (time.monotonic(), entries)

    def invalidate(self, path: Path | None = None) -> None:
        with self._lock:
            if path is None:
                self._dirs.clear()
                return
            resolved = path.resolve()
            self._dirs.pop(resolved, None)
            self._dirs.pop(resolved.parent, None)


SEARCH_INDEX_CACHE = _SearchIndexCache()


def invalidate_search_cache(path: Path | None = None) -> None:
    """Invalidate cached directory entries after file/folder mutations."""
    SEARCH_INDEX_CACHE.invalidate(path)


def _build_staged_roots(
    permission_manager: PermissionManager,
    directory: str | None,
    location_hint: str = "",
) -> list[list[Path]]:
    """Build staged root lists: stage 1 (user/requested), stage 2 (other user folders), stage 3 (drives)."""
    folders = discover_user_folders()
    folder_by_lower = {k.lower(): v for k, v in folders.items()}

    if directory and directory.strip() not in {"", "*", "GLOBAL", "global"}:
        raw = directory.strip()
        if raw.lower() in folder_by_lower:
            validated = permission_manager.validate_path(str(folder_by_lower[raw.lower()]))
        else:
            validated = permission_manager.validate_path(raw)
        if not validated.is_dir():
            raise ValueError(f"Not a directory: {validated}")
        return [[validated]]

    if location_hint and location_hint.strip().lower() in folder_by_lower:
        target = folder_by_lower[location_hint.strip().lower()]
        try:
            validated = permission_manager.validate_path(str(target))
            if validated.is_dir():
                return [[validated]]
        except PermissionErrorDetail:
            pass

    if not permission_manager.is_global_scope:
        roots = [d for d in permission_manager.allowed_dirs if d.is_dir()]
        return [roots] if roots else []

    # Staged global scope: project dir -> Desktop/Documents/Downloads -> other user folders -> drives
    stage1: list[Path] = []
    for cand in permission_manager.allowed_dirs:
        if cand.is_dir() and cand not in stage1:
            stage1.append(cand)
    for key in ("Desktop", "Documents", "Downloads"):
        p = folders.get(key)
        if p is not None and p.is_dir() and p not in stage1:
            stage1.append(p)

    stage2: list[Path] = []
    for key in ("Pictures", "Music", "Videos"):
        p = folders.get(key)
        if p is not None and p.is_dir() and p not in stage1 and p not in stage2:
            stage2.append(p)

    stage3: list[Path] = []
    index = permission_manager.get_filesystem_index(refresh=False)
    for drv in index.drives:
        if drv.status in (DriveStatus.ACCESSIBLE, DriveStatus.PARTIALLY_ACCESSIBLE):
            rp = Path(drv.root)
            if rp.is_dir() and rp not in stage1 and rp not in stage2:
                stage3.append(rp)

    stages = [s for s in (stage1, stage2, stage3) if s]
    return stages


def search_filesystem_smart(
    permission_manager: PermissionManager,
    query: SearchQuery | None = None,
    pattern: str = "*",
    directory: str | None = None,
    extensions: str | Sequence[str] | None = None,
    content_query: str = "",
    max_results: int = 100,
    max_dirs: int = 10000,
    max_file_bytes: int = 262144,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    use_cache: bool = True,
) -> SearchResultSummary:
    """Perform staged, ranked, bounded filesystem search without loading file contents for name searches."""
    q_obj = query
    if q_obj is None:
        q_obj = SearchQuery(
            filename=pattern,
            extension=Path(pattern).suffix.lower() if ("." in pattern and "*" not in pattern) else "",
            location=directory or "",
            content_query=content_query,
            search_kind="content" if content_query.strip() else "name",
        )

    ext_filter = _parse_extensions(extensions)
    if q_obj.search_kind == "extension" and q_obj.extension and not ext_filter:
        ext_filter = frozenset({q_obj.extension})

    c_query = (content_query or q_obj.content_query or "").strip().lower()
    fname_query = (q_obj.filename or pattern or "*").strip() or "*"
    explicit_ext = q_obj.extension.lower() if q_obj.extension else ""
    limit = max(1, min(int(max_results), 500))

    stages = _build_staged_roots(permission_manager, directory, q_obj.location)
    if not stages:
        return SearchResultSummary(matches=(), query=q_obj)

    candidates: list[tuple[float, str, Path, int, float]] = []
    visited_dirs: set[Path] = set()
    dirs_scanned = 0
    files_scanned = 0
    inaccessible_skipped = 0
    skipped_locations: list[str] = []
    roots_searched: list[str] = []
    cancelled = False
    truncated = False

    for stage_roots in stages:
        for r in stage_roots:
            if str(r) not in roots_searched:
                roots_searched.append(str(r))

        stack: list[Path] = list(reversed(stage_roots))
        while stack:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if dirs_scanned >= max_dirs:
                truncated = True
                break

            current = stack.pop()
            try:
                resolved_dir = current.resolve()
            except OSError:
                inaccessible_skipped += 1
                if len(skipped_locations) < 20:
                    skipped_locations.append(str(current))
                continue

            if resolved_dir in visited_dirs:
                continue
            visited_dirs.add(resolved_dir)
            dirs_scanned += 1

            if on_progress is not None and dirs_scanned % 25 == 0:
                on_progress(dirs_scanned, str(current))

            cached = SEARCH_INDEX_CACHE.get_entries(resolved_dir) if use_cache else None
            if cached is None:
                raw_entries: list[tuple[str, str, bool]] = []
                try:
                    with os.scandir(current) as it:
                        for entry in it:
                            try:
                                if entry.is_symlink():
                                    continue
                                is_d = entry.is_dir(follow_symlinks=False)
                                raw_entries.append((entry.name, entry.path, is_d))
                            except OSError:
                                inaccessible_skipped += 1
                                continue
                except PermissionError:
                    inaccessible_skipped += 1
                    if len(skipped_locations) < 20:
                        skipped_locations.append(str(current))
                    continue
                except OSError:
                    inaccessible_skipped += 1
                    if len(skipped_locations) < 20:
                        skipped_locations.append(str(current))
                    continue
                cached = tuple(raw_entries)
                if use_cache:
                    SEARCH_INDEX_CACHE.put_entries(resolved_dir, cached)

            sub_dirs: list[Path] = []
            for entry_name, entry_path_str, is_dir in cached:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                entry_path = Path(entry_path_str)
                low_name = entry_name.lower()

                if is_dir:
                    if low_name in _EXCLUDED_DIR_NAMES:
                        continue
                    sub_dirs.append(entry_path)
                    continue

                files_scanned += 1
                if _is_sensitive_filename(entry_path):
                    continue

                if ext_filter and entry_path.suffix.lower() not in ext_filter:
                    continue

                if c_query:
                    if entry_path.suffix.lower() not in SEARCHABLE_TEXT_EXTENSIONS:
                        continue
                    if fname_query != "*" and not fnmatch.fnmatch(low_name, fname_query.lower()):
                        continue
                    try:
                        st = entry_path.stat()
                        if st.st_size > max_file_bytes:
                            continue
                        permission_manager.validate_path(str(entry_path))
                        text = entry_path.read_text(encoding="utf-8", errors="ignore")
                    except (PermissionError, PermissionErrorDetail, OSError):
                        inaccessible_skipped += 1
                        continue
                    if c_query not in text.lower():
                        continue
                    candidates.append((1.0, "content_match", entry_path, st.st_size, st.st_mtime))
                else:
                    if q_obj.search_kind == "extension":
                        match_res = ("extension_match", 1.0)
                    else:
                        match_res = _score_filename_match(
                            fname_query,
                            entry_name,
                            explicit_ext=explicit_ext,
                            exact_only=q_obj.exact_only,
                        )
                    if match_res is None:
                        continue
                    mtype, conf = match_res
                    try:
                        st = entry_path.stat()
                        f_size = st.st_size
                        f_mtime = st.st_mtime
                    except OSError:
                        f_size = 0
                        f_mtime = 0.0
                    candidates.append((conf, mtype, entry_path, f_size, f_mtime))

                if len(candidates) >= limit * 4:
                    truncated = True
                    break

            if cancelled or truncated:
                break

            for d in reversed(sorted(sub_dirs, key=lambda p: p.name.lower())):
                stack.append(d)

        if cancelled or truncated:
            break
        # Early-stop staged global search if we already found exact/high-confidence hits in user folders
        if any(c[0] >= 0.92 for c in candidates):
            break

    # Sort descending by confidence, preferring exact extension when requested, then shortest path
    candidates.sort(key=lambda c: (-c[0], len(str(c[2])), str(c[2]).lower()))
    top = candidates[:limit]

    items: list[SearchMatchItem] = []
    matches: list[str] = []
    for idx, (conf, mtype, p, sz, mt) in enumerate(top, 1):
        mtime_iso = (
            datetime.fromtimestamp(mt, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if mt > 0
            else ""
        )
        items.append(
            SearchMatchItem(
                filename=p.name,
                path=str(p),
                extension=p.suffix.lower(),
                size_bytes=sz,
                modified_iso=mtime_iso,
                match_type=mtype,
                confidence=round(conf, 3),
                rank=idx,
            )
        )
        matches.append(str(p))

    return SearchResultSummary(
        matches=tuple(matches),
        items=tuple(items),
        directories_scanned=dirs_scanned,
        files_scanned=files_scanned,
        inaccessible_skipped=inaccessible_skipped,
        skipped_locations=tuple(skipped_locations),
        cancelled=cancelled,
        truncated=truncated,
        incomplete_search=bool(cancelled or truncated or inaccessible_skipped > 0),
        roots_searched=tuple(roots_searched),
        query=q_obj,
    )


def search_filesystem(
    permission_manager: PermissionManager,
    pattern: str = "*",
    directory: str | None = None,
    extensions: str | Sequence[str] | None = None,
    content_query: str = "",
    max_results: int = 100,
    max_dirs: int = 10000,
    max_file_bytes: int = 262144,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> SearchResultSummary:
    """Backward-compatible entry point delegating to `search_filesystem_smart`."""
    q = SearchQuery(
        filename=pattern,
        extension=Path(pattern).suffix.lower() if ("." in pattern and "*" not in pattern) else "",
        location=directory or "",
        content_query=content_query,
        search_kind="content" if content_query.strip() else "name",
    )
    return search_filesystem_smart(
        permission_manager=permission_manager,
        query=q,
        pattern=pattern,
        directory=directory,
        extensions=extensions,
        content_query=content_query,
        max_results=max_results,
        max_dirs=max_dirs,
        max_file_bytes=max_file_bytes,
        cancel_event=cancel_event,
        on_progress=on_progress,
    )
