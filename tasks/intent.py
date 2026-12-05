"""Explicit filesystem intent classification and operation-tool compatibility guard."""

from __future__ import annotations

from dataclasses import dataclass
import re


class FilesystemIntent:
    """Canonical filesystem operation intents."""

    RENAME_FILE = "RENAME_FILE"
    RENAME_DIRECTORY = "RENAME_DIRECTORY"
    MOVE_FILE = "MOVE_FILE"
    MOVE_DIRECTORY = "MOVE_DIRECTORY"
    EDIT_FILE_CONTENT = "EDIT_FILE_CONTENT"
    CREATE_FILE = "CREATE_FILE"
    CREATE_DIRECTORY = "CREATE_DIRECTORY"
    DELETE_FILE = "DELETE_FILE"
    READ_FILE = "READ_FILE"
    LIST_DIRECTORY = "LIST_DIRECTORY"
    SEARCH_FILES = "SEARCH_FILES"
    GENERAL = "GENERAL"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class IntentClassification:
    """Result of classifying a user's filesystem request."""

    intent: str
    reason: str
    clarification_question: str = ""


_COMPATIBLE_TOOLS: dict[str, frozenset[str]] = {
    FilesystemIntent.RENAME_FILE: frozenset({"rename_file"}),
    FilesystemIntent.RENAME_DIRECTORY: frozenset({"rename_directory"}),
    FilesystemIntent.MOVE_FILE: frozenset({"move_file", "move_path"}),
    FilesystemIntent.MOVE_DIRECTORY: frozenset({"move_directory", "move_path"}),
    FilesystemIntent.EDIT_FILE_CONTENT: frozenset({"edit_text_file", "read_file"}),
    FilesystemIntent.CREATE_FILE: frozenset({"create_text_file", "create_directory"}),
    FilesystemIntent.CREATE_DIRECTORY: frozenset({"create_directory"}),
    FilesystemIntent.DELETE_FILE: frozenset({"delete_file"}),
    FilesystemIntent.READ_FILE: frozenset({"read_file"}),
    FilesystemIntent.LIST_DIRECTORY: frozenset({"list_directory"}),
    FilesystemIntent.SEARCH_FILES: frozenset({"search_files"}),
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


def classify_filesystem_intent(request_text: str) -> IntentClassification:
    """Classify a user request into an explicit filesystem operation intent."""
    text = (request_text or "").strip()
    low = text.lower()
    if not low:
        return IntentClassification(FilesystemIntent.GENERAL, "Empty request.")

    # 1. Explicit content modification (check before generic 'change')
    content_patterns = (
        r"\bchange\s+(the\s+)?(text|content|contents|body)\b",
        r"\b(replace|update|modify|edit|rewrite|append)\s+(the\s+)?(text|content|contents|lines?|body)\b",
        r"\bchange\s+.+\s+to\s+say\b",
        r"\b(edit|rewrite|modify)\s+(the\s+)?(file|script|document)\b",
        r"\brewrite\b",
        r"\binside\s+.+\b(change|replace|edit|update|set)\s+(the\s+)?(text|content|contents)\b",
    )
    if any(re.search(pat, low) for pat in content_patterns):
        return IntentClassification(
            FilesystemIntent.EDIT_FILE_CONTENT,
            "Request specifies modifying file text/content.",
        )

    # 2. Explicit rename / filename change
    rename_patterns = (
        r"\brename\b",
        r"\bchange\s+(the\s+)?(file\s*name|filename|name\s+of)\b",
        r"\bcall\s+(this|the|that)\s+(file|folder|directory)\b",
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

    # 3. Ambiguous "change the file <name>" without specifying name vs content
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

    # 4. Explicit move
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

    # 5. Delete
    if re.search(r"\b(delete|remove|erase)\b", low) and not re.search(r"\b(text|line|content)\b", low):
        return IntentClassification(
            FilesystemIntent.DELETE_FILE,
            "Request specifies deleting a file.",
        )

    # 6. Create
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

    # 7. Read / List / Search
    if re.search(r"\b(read|show\s+contents|cat|print\s+contents)\b", low):
        return IntentClassification(FilesystemIntent.READ_FILE, "Request specifies reading a file.")
    if re.search(r"\b(list|show\s+files|ls|dir)\b", low):
        return IntentClassification(FilesystemIntent.LIST_DIRECTORY, "Request specifies listing a directory.")
    if re.search(r"\b(search|find)\b", low):
        return IntentClassification(FilesystemIntent.SEARCH_FILES, "Request specifies searching files.")

    return IntentClassification(FilesystemIntent.GENERAL, "General or multi-step request.")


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
