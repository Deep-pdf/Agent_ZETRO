"""Structured Web Research Agent helpers and TaskPlan builder for ZETRO Phase 23."""

from __future__ import annotations

import re
from urllib.parse import quote_plus

from tasks.intent import FilesystemIntent
from tasks.models import PlanStep, RetryPolicy, TaskPlan, VerificationSpec

_WORD_TO_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}


def build_search_url(query: str) -> str:
    """Build a static-HTML DuckDuckGo search URL without inventing results."""
    cleaned = " ".join((query or "").strip().split())
    return f"https://html.duckduckgo.com/html/?q={quote_plus(cleaned)}"


def parse_web_research_request(request_text: str) -> tuple[str, int, str, str | None]:
    """Extract (topic, source_count, output_path, explicit_url) from a research prompt."""
    text = (request_text or "").strip()
    url_match = re.search(r"https?://[^\s,'\"]+", text)
    explicit_url = url_match.group(0).rstrip(".,;)") if url_match else None

    count = 3
    count_match = re.search(
        r"\b(?:visit|open|read|check)\s+(one|two|three|four|five|\d+)\s+(?:reliable\s+)?(?:sources?|pages?|links?|sites?|results?)\b",
        text,
        re.IGNORECASE,
    )
    if count_match:
        raw_c = count_match.group(1).lower()
        count = _WORD_TO_NUM.get(raw_c, int(raw_c) if raw_c.isdigit() else 3)
        count = max(1, min(count, 5))

    # Extract output path or filename
    file_match = re.search(
        r"\b([A-Za-z0-9_\-]+\.(?:txt|md))\b",
        text,
        re.IGNORECASE,
    )
    in_docs = bool(re.search(r"\bdocuments\b", text, re.IGNORECASE))
    if file_match:
        fname = file_match.group(1)
        output_path = f"Documents/{fname}" if in_docs else fname
    else:
        slug_src = re.sub(r"https?://\S+", "", text).lower()
        slug_src = re.sub(r"\b(search|for|the|latest|visit|three|two|sources|summarize|save|report|in|documents)\b", " ", slug_src)
        words = [w for w in re.findall(r"[a-z0-9]+", slug_src) if len(w) > 1][:4]
        slug = "_".join(words) if words else "web_research"
        base_dir = "Documents/" if in_docs or True else ""
        output_path = f"{base_dir}{slug}_report.txt"

    # Extract search topic
    topic_match = re.search(
        r"(?:search(?:\s+the\s+web)?\s+for|research|look\s+up)\s+(?:the\s+)?(.+?)(?:,|\band\b|\bthen\b|\bvisit\b|\bopen\b|\bsummarize\b|\bsave\b|$)",
        text,
        re.IGNORECASE,
    )
    topic = topic_match.group(1).strip(" .,'\"") if topic_match else text
    if not topic:
        topic = text

    return topic, count, output_path, explicit_url


def build_web_research_plan(
    task_id: str,
    request_text: str,
    *,
    max_retries: int = 1,
) -> TaskPlan:
    """Build a deterministic multi-step web research TaskPlan.

    Steps:
    1. Open search URL (or explicit URL) in Chromium
    2. Read search results page
    3. Extract result links
    4..N. Visit each source URL and read its content
    N+1. Summarize all visited sources while preserving source URLs
    N+2. Save the report to Documents/<report>.txt
    N+3. Read back and verify the saved report file
    """
    topic, source_count, output_path, explicit_url = parse_web_research_request(request_text)
    start_url = explicit_url or build_search_url(topic)

    steps: list[PlanStep] = [
        PlanStep(
            step_id=1,
            title=f"Open browser at search results for '{topic[:40]}'",
            operation_type=FilesystemIntent.WEB_RESEARCH,
            tool_name="browser_open",
            arguments={"url": start_url, "headless": True},
            dependencies=[],
            expected_result="Browser opened at search page.",
            retry_policy=RetryPolicy(max_retries=max_retries),
            verification=VerificationSpec(kind="tool_success"),
        ),
        PlanStep(
            step_id=2,
            title="Read search results page",
            operation_type=FilesystemIntent.WEB_RESEARCH,
            tool_name="browser_read_page",
            arguments={"max_chars": 4000},
            dependencies=[1],
            expected_result="Search page text captured.",
            retry_policy=RetryPolicy(max_retries=max_retries),
            verification=VerificationSpec(kind="tool_success"),
        ),
        PlanStep(
            step_id=3,
            title="Extract result links",
            operation_type=FilesystemIntent.WEB_RESEARCH,
            tool_name="browser_extract_links",
            arguments={"max_links": max(10, source_count * 3)},
            dependencies=[2],
            expected_result="Candidate source URLs extracted.",
            retry_policy=RetryPolicy(max_retries=max_retries),
            verification=VerificationSpec(kind="tool_success"),
        ),
    ]

    next_id = 4
    read_step_ids: list[int] = []
    prev_dep = 3
    for idx in range(1, source_count + 1):
        nav_id = next_id
        read_id = next_id + 1
        next_id += 2
        steps.append(
            PlanStep(
                step_id=nav_id,
                title=f"Visit source {idx}",
                operation_type=FilesystemIntent.WEB_RESEARCH,
                tool_name="browser_navigate",
                arguments={"url": f"{{{{step_3.link_{idx}}}}}"},
                dependencies=[prev_dep],
                expected_result=f"Source {idx} loaded.",
                retry_policy=RetryPolicy(max_retries=max_retries),
                verification=VerificationSpec(kind="tool_success"),
            )
        )
        steps.append(
            PlanStep(
                step_id=read_id,
                title=f"Read source {idx} content",
                operation_type=FilesystemIntent.WEB_RESEARCH,
                tool_name="browser_read_page",
                arguments={"max_chars": 5000},
                dependencies=[nav_id],
                expected_result=f"Source {idx} text extracted.",
                retry_policy=RetryPolicy(max_retries=max_retries),
                verification=VerificationSpec(kind="tool_success"),
            )
        )
        read_step_ids.append(read_id)
        prev_dep = read_id

    sources_block = "\n\n".join(f"{{{{step_{sid}.formatted_source}}}}" for sid in read_step_ids)
    urls_block = "\n".join(f"- {{{{step_{sid}.url}}}} ({{{{step_{sid}.title}}}})" for sid in read_step_ids)

    sum_id = next_id
    steps.append(
        PlanStep(
            step_id=sum_id,
            title="Summarize research findings with source URLs",
            operation_type=FilesystemIntent.WEB_RESEARCH,
            tool_name="llm_summarize",
            arguments={
                "content": sources_block,
                "instruction": (
                    f"Summarize the key findings for: {request_text}. "
                    "Preserve the exact source URLs in the summary."
                ),
            },
            dependencies=read_step_ids,
            expected_result="Structured research summary produced.",
            retry_policy=RetryPolicy(max_retries=max_retries),
            verification=VerificationSpec(kind="tool_success"),
        )
    )

    save_id = sum_id + 1
    report_body = (
        f"# ZETRO Web Research Report\n"
        f"Topic: {topic}\n\n"
        f"{{{{step_{sum_id}.summary}}}}\n\n"
        f"## Sources\n"
        f"{urls_block}\n"
    )
    steps.append(
        PlanStep(
            step_id=save_id,
            title=f"Save research report to {output_path}",
            operation_type=FilesystemIntent.CREATE_FILE,
            tool_name="create_text_file",
            arguments={"path": output_path, "content": report_body},
            dependencies=[sum_id],
            expected_result=f"Report saved to {output_path}.",
            retry_policy=RetryPolicy(max_retries=max_retries),
            verification=VerificationSpec(kind="tool_success"),
        )
    )

    verify_id = save_id + 1
    steps.append(
        PlanStep(
            step_id=verify_id,
            title="Verify saved research report",
            operation_type=FilesystemIntent.READ_FILE,
            tool_name="read_file",
            arguments={"path": f"{{{{step_{save_id}.path}}}}"},
            dependencies=[save_id],
            expected_result="Saved research report verified on disk.",
            retry_policy=RetryPolicy(max_retries=0),
            verification=VerificationSpec(
                kind="file_non_empty",
                target_path=f"{{{{step_{save_id}.path}}}}",
            ),
        )
    )

    return TaskPlan(
        task_id=task_id,
        original_request=request_text,
        objective=f"Research '{topic}' across {source_count} source(s) and save report to {output_path}",
        steps=steps,
    )
