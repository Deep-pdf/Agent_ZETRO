"""Explicit filesystem intent classification, canonical OperationSpec, and compatibility guard."""

from __future__ import annotations

from dataclasses import dataclass
import re


class FilesystemIntent:
    """Canonical filesystem operation intents."""

    RENAME_FILE = "RENAME_FILE"
    RENAME_DIRECTORY = "RENAME_DIRECTORY"
    MOVE_FILE = "MOVE_FILE"
    MOVE_DIRECTORY = "MOVE_DIRECTORY"
    EDIT_TEXT_REPLACE = "EDIT_TEXT_REPLACE"
    EDIT_FILE_CONTENT = EDIT_TEXT_REPLACE  # backward-compatible alias
    OVERWRITE_FILE = "OVERWRITE_FILE"
    APPEND_FILE = "APPEND_FILE"
    COPY_FILE = "COPY_FILE"
    OVERWRITE_AND_COPY = "OVERWRITE_AND_COPY"
    CREATE_FILE = "CREATE_FILE"
    CREATE_DIRECTORY = "CREATE_DIRECTORY"
    DELETE_FILE = "DELETE_FILE"
    READ_FILE = "READ_FILE"
    LIST_DIRECTORY = "LIST_DIRECTORY"
    SEARCH_FILES = "SEARCH_FILES"
    BROWSER_TASK = "BROWSER_TASK"
    WEB_RESEARCH = "WEB_RESEARCH"
    MULTI_STEP = "MULTI_STEP"
    GENERAL = "GENERAL"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class IntentClassification:
    """Result of classifying a user's filesystem request."""

    intent: str
    reason: str
    clarification_question: str = ""
    sub_operations: tuple[str, ...] = ()


@dataclass(frozen=True)
class OperationSpec:
    """Single authoritative structured operation object passed across all pipeline stages."""

    operation: str
    source_path: str | None = None
    new_name: str | None = None
    target_path: str | None = None
    allowed_tools: tuple[str, ...] = ()
    sub_operations: tuple[str, ...] = ()
    reason: str = ""
    clarification_question: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "operation": self.operation,
            "source_path": self.source_path,
            "new_name": self.new_name,
            "target_path": self.target_path,
            "sub_operations": list(self.sub_operations),
        }


_READ_ONLY_DISCOVERY: tuple[str, ...] = (
    "list_directory",
    "search_files",
    "search_files_by_name",
    "search_files_by_extension",
    "search_files_by_content",
    "get_file_metadata",
)

OPERATION_ALLOWED_TOOLS: dict[str, tuple[str, ...]] = {
    FilesystemIntent.RENAME_FILE: ("rename_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.RENAME_DIRECTORY: ("rename_directory", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.MOVE_FILE: ("move_file", "move_path", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.MOVE_DIRECTORY: ("move_directory", "move_path", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.EDIT_TEXT_REPLACE: ("edit_text_file", "read_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.OVERWRITE_FILE: ("overwrite_file", "read_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.APPEND_FILE: ("append_file", "read_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.COPY_FILE: ("copy_file", "read_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.OVERWRITE_AND_COPY: ("overwrite_file", "copy_file", "read_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.CREATE_FILE: ("create_text_file", "create_directory", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.CREATE_DIRECTORY: ("create_directory", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.DELETE_FILE: ("delete_file", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.READ_FILE: ("read_file", "get_file_metadata", *_READ_ONLY_DISCOVERY),
    FilesystemIntent.LIST_DIRECTORY: ("list_directory",),
    FilesystemIntent.SEARCH_FILES: (
        "search_files_by_name",
        "search_files_by_extension",
        "search_files_by_content",
        "search_files",
        "list_directory",
        "get_file_metadata",
    ),
    FilesystemIntent.BROWSER_TASK: (
        "browser_open",
        "browser_navigate",
        "browser_new_tab",
        "browser_close_tab",
        "browser_switch_tab",
        "browser_list_tabs",
        "browser_click",
        "browser_click_at",
        "browser_move_pointer",
        "browser_type",
        "browser_fill",
        "browser_press_key",
        "browser_scroll",
        "browser_refresh",
        "browser_read_page",
        "browser_inspect",
        "browser_observe",
        "browser_play_media",
        "browser_hybrid_agent",
        "browser_action",
        "browser_find_text",
        "browser_extract_links",
        "browser_take_screenshot",
        "browser_go_back",
        "browser_go_forward",
        "create_text_file",
        "read_file",
    ),
    FilesystemIntent.WEB_RESEARCH: (
        "browser_open",
        "browser_navigate",
        "browser_new_tab",
        "browser_close_tab",
        "browser_list_tabs",
        "browser_read_page",
        "browser_find_text",
        "browser_extract_links",
        "browser_scroll",
        "browser_take_screenshot",
        "create_text_file",
        "read_file",
        "llm_summarize",
    ),
}

_COMPATIBLE_TOOLS: dict[str, frozenset[str]] = {
    op: frozenset(tools) for op, tools in OPERATION_ALLOWED_TOOLS.items()
}

_DIR_WORDS_RE = re.compile(r"\b(folder|directory|dir)\b", re.IGNORECASE)
_FILE_WORDS_RE = re.compile(r"\b(file|script|document|note|txt|py|md|json)\b", re.IGNORECASE)
_EXT_RE = re.compile(r"\.[a-z0-9]{1,8}\b", re.IGNORECASE)


def _targets_directory(low: str) -> bool:
    has_dir = bool(_DIR_WORDS_RE.search(low))
    has_file = bool(_FILE_WORDS_RE.search(low)) or bool(_EXT_RE.search(low))
    if has_dir and not has_file:
        return True
    if re.search(r"\b(rename|move)\s+(the\s+)?(folder|directory|dir)\b", low):
        return True
    return False


def _is_overwrite_phrase(low: str) -> bool:
    overwrite_patterns = (
        r"\bchange\s+(the\s+)?(text|content|contents|body)\b",
        r"\b(replace|overwrite|rewrite)\s+(everything|all|the\s+entire|the\s+whole|the\s+content|the\s+contents)\b",
        r"\brewrite\b",
        r"\bchange\s+.+\s+to\s+say\b",
        r"\binside\s+.+\b(change|replace|set)\s+(the\s+)?(text|content|contents)\b",
    )
    return any(re.search(pat, low) for pat in overwrite_patterns)


def _is_copy_phrase(low: str) -> bool:
    return bool(
        re.search(r"\b(create|make|save)\s+(a\s+)?copy\b", low)
        or re.search(r"\bcopy\b.+\b(to|into|inside)\b", low)
    )


def classify_filesystem_intent(request_text: str) -> IntentClassification:
    """Classify a user request into an explicit filesystem operation intent."""
    text = (request_text or "").strip()
    low = text.lower()
    if not low:
        return IntentClassification(FilesystemIntent.GENERAL, "Empty request.")

    # 0. Web research / browser automation
    has_url = bool(re.search(r"https?://", low))
    has_site_search = bool(
        re.search(
            r"\b(?:open|go\s+to|visit|check|launch|use)\s+(?:chrome|google|gmail|youtube|pinterest|bing|duckduckgo|github|wikipedia|reddit|amazon|flipkart|linkedin|whatsapp|chatgpt|instagram|facebook|twitter)\b",
            low,
        )
    )
    has_domain = bool(re.search(r"\b[a-z0-9-]+\.(?:com|org|net|io|dev|in|co)\b", low))
    has_browser_words = bool(
        re.search(
            r"\b(browser|chrome|webpage|web\s*page|website|tab|screenshot|scroll|click\s+on|navigate\s+to|gmail|youtube|pinterest|amazon|flipkart|chatgpt|whatsapp)\b",
            low,
        )
        or has_site_search
        or has_domain
    )
    has_research_words = bool(
        re.search(
            r"\b(research|web\s+search|search\s+online|search\s+the\s+web|sources?|articles?)\b",
            low,
        )
        or (
            not has_site_search
            and re.search(r"\bsearch\s+(?:for|about)\b", low)
            and re.search(r"\b(visit|open|sources?|pages?|links?|summarize|website)\b", low)
        )
    )
    if has_research_words:
        return IntentClassification(
            FilesystemIntent.WEB_RESEARCH,
            "Request specifies multi-step web research using browser tools.",
        )
    if has_url or has_browser_words:
        return IntentClassification(
            FilesystemIntent.BROWSER_TASK,
            "Request specifies browser automation.",
        )

    # 1. Compound sequential update + copy (e.g. "Change the content of yo yo to ... and create a copy ... inside Documents")
    if _is_overwrite_phrase(low) and _is_copy_phrase(low) and not re.search(r"\b(rename|delete|move)\b", low):
        return IntentClassification(
            FilesystemIntent.OVERWRITE_AND_COPY,
            "Request specifies overwriting a file and then copying it to a destination.",
            sub_operations=(FilesystemIntent.OVERWRITE_FILE, FilesystemIntent.COPY_FILE),
        )

    # 1b. Multi-step workflow combining multiple distinct filesystem actions (e.g. create + write + rename + copy)
    has_dir_create = bool(
        re.search(r"\b(create|make|new)\s+(?:a\s+)?(?:folder|directory|dir)\b", low)
    )
    has_file_op = bool(
        _FILE_WORDS_RE.search(low) or _EXT_RE.search(low)
    ) and bool(
        re.search(r"\b(create|make|write|append|overwrite|copy|move|rename|read|verify|summar)\b", low)
    )
    if has_dir_create and has_file_op and ("," in low or " and " in low or " then " in low or "." in low):
        return IntentClassification(
            FilesystemIntent.MULTI_STEP,
            "Request combines directory creation with file creation/editing/verification.",
        )

    distinct_verbs = 0
    if re.search(r"\b(create|make|new)\b", low) and not _is_copy_phrase(low):
        distinct_verbs += 1
    if re.search(r"\brename\b", low):
        distinct_verbs += 1
    if _is_copy_phrase(low):
        distinct_verbs += 1
    if re.search(r"\bmove\b", low):
        distinct_verbs += 1
    if re.search(r"\b(delete|remove|erase)\b", low):
        distinct_verbs += 1
    if _is_overwrite_phrase(low) or re.search(r"\b(write|append)\b", low):
        distinct_verbs += 1
    if distinct_verbs >= 2 and ("," in low or " and " in low or " then " in low or "." in low):
        return IntentClassification(
            FilesystemIntent.MULTI_STEP,
            "Request combines multiple sequential filesystem operations.",
        )

    # 2. Explicit append
    if re.search(r"\b(append|add\s+.+\s+to\s+the\s+end\s+of)\b", low):
        return IntentClassification(
            FilesystemIntent.APPEND_FILE,
            "Request specifies appending text to an existing file.",
        )

    # 3. Partial text replacement (e.g. "Replace the word old with new in test.txt")
    if re.search(r"\breplace\s+(the\s+)?(word|phrase|text|line|string)\b.+\bwith\b", low) or re.search(
        r"\breplace\s+['\"].+['\"]\s+with\b", low
    ):
        return IntentClassification(
            FilesystemIntent.EDIT_TEXT_REPLACE,
            "Request specifies replacing a specific section of text inside a file.",
        )

    # 4. Full-file overwrite
    if _is_overwrite_phrase(low):
        return IntentClassification(
            FilesystemIntent.OVERWRITE_FILE,
            "Request specifies replacing the entire contents of a file.",
        )

    # 5. Explicit copy without editing
    if _is_copy_phrase(low):
        return IntentClassification(
            FilesystemIntent.COPY_FILE,
            "Request specifies copying a file to another directory.",
        )

    # 6. Explicit rename / filename change (even if 'change', 'update', or 'modify' is used)
    rename_patterns = (
        r"\brename\b",
        r"\b(change|update|modify|edit|set)\s+(the\s+)?(file\s*name|filename|name\s+of)\b",
        r"\b(file'?s?\s+name|folder'?s?\s+name)\b",
        r"\bcall\s+(it|this|the|that)(\s+(file|folder|directory))?\b",
        r"\bnew\s+(file\s*name|filename|name)\b",
    )
    if any(re.search(pat, low) for pat in rename_patterns):
        if _targets_directory(low):
            return IntentClassification(
                FilesystemIntent.RENAME_DIRECTORY,
                "Request specifies renaming a directory/folder.",
            )
        return IntentClassification(
            FilesystemIntent.RENAME_FILE,
            "Request specifies renaming a file without modifying contents.",
        )

    # 7. Generic edit/modify file -> partial edit
    if re.search(r"\b(edit|modify)\s+(the\s+)?(file|script|document)\b", low):
        return IntentClassification(
            FilesystemIntent.EDIT_TEXT_REPLACE,
            "Request specifies editing a file's contents.",
        )

    # 8. Ambiguous "change the file <name>" without specifying name vs content
    if re.search(r"^\s*change\s+(the\s+)?file\b", low) and not re.search(
        r"\b(text|content|contents|name|filename)\b", low
    ):
        return IntentClassification(
            FilesystemIntent.AMBIGUOUS,
            "Request says 'change the file' without specifying filename vs content.",
            clarification_question=(
                "Your request is ambiguous: do you want to rename the file, "
                "or edit the text content inside the file?"
            ),
        )

    # 9. Explicit move
    if re.search(r"\bmove\b", low) and re.search(r"\b(to|into|inside)\b", low):
        if _targets_directory(low):
            return IntentClassification(
                FilesystemIntent.MOVE_DIRECTORY,
                "Request specifies moving a directory.",
            )
        return IntentClassification(
            FilesystemIntent.MOVE_FILE,
            "Request specifies moving a file.",
        )

    # 10. Delete
    if re.search(r"\b(delete|remove|erase)\b", low) and not re.search(r"\b(text|line|content)\b", low):
        return IntentClassification(
            FilesystemIntent.DELETE_FILE,
            "Request specifies deleting a file.",
        )

    # 11. Create
    if re.search(r"\b(create|make|new)\b", low):
        if _targets_directory(low) and not re.search(r"\b(create|make)\s+(a\s+)?(text\s+)?file\b", low):
            return IntentClassification(
                FilesystemIntent.CREATE_DIRECTORY,
                "Request specifies creating a directory.",
            )
        if _FILE_WORDS_RE.search(low) or _EXT_RE.search(low):
            return IntentClassification(
                FilesystemIntent.CREATE_FILE,
                "Request specifies creating a file.",
            )

    # 12. Read / List / Search
    if re.search(r"\b(read|show\s+contents|cat|print\s+contents)\b", low):
        return IntentClassification(FilesystemIntent.READ_FILE, "Request specifies reading a file.")
    if re.search(r"\b(list|show\s+files|ls|dir)\b", low):
        return IntentClassification(FilesystemIntent.LIST_DIRECTORY, "Request specifies listing a directory.")
    if re.search(r"\b(search|find)\b", low):
        return IntentClassification(FilesystemIntent.SEARCH_FILES, "Request specifies searching files.")

    return IntentClassification(FilesystemIntent.GENERAL, "General or multi-step request.")


def build_operation_spec(request_text: str) -> OperationSpec:
    """Create the single authoritative OperationSpec for a task."""
    cls = classify_filesystem_intent(request_text)
    allowed = OPERATION_ALLOWED_TOOLS.get(cls.intent, ())
    return OperationSpec(
        operation=cls.intent,
        allowed_tools=allowed,
        sub_operations=cls.sub_operations,
        reason=cls.reason,
        clarification_question=cls.clarification_question,
    )


def validate_tool_for_intent(intent: str, tool_name: str) -> tuple[bool, str]:
    """Enforce strict compatibility between classified intent and selected tool."""
    allowed = _COMPATIBLE_TOOLS.get(intent)
    if allowed is None:
        return True, ""
    if tool_name in allowed:
        return True, ""
    expected = ", ".join(sorted(allowed))
    return (
        False,
        f"Operation mismatch: intent '{intent}' cannot invoke '{tool_name}'. "
        f"Allowed tool(s): {expected}.",
    )
