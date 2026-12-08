"""Structured Multimodal Visual Reasoning Engine & Visual Task Loop (Phases 4, 7, 10)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import threading
import time
from typing import Any

from pydantic import BaseModel, Field, field_validator

from browser.screenshot import ScreenshotArtifact, ScreenshotEngine
from providers.base_provider import BaseProvider, ChatMessage, ImageAttachment, ProviderError

VALID_VISUAL_ACTIONS: frozenset[str] = frozenset(
    {"CLICK", "TYPE", "FILL", "PRESS_KEY", "SCROLL", "NAVIGATE", "PLAY_MEDIA", "WAIT", "DONE", "LOGIN_REQUIRED", "NONE"}
)


class VisualDecision(BaseModel):
    """Strict validated schema returned by a multimodal vision model."""

    observation_summary: str = Field(min_length=1)
    identified_target: str = ""
    dom_selector: str = ""
    target_type: str = "none"
    visible_text: str = ""
    bounding_box: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    center_coordinates: list[float] = Field(default_factory=lambda: [0.5, 0.5])
    confidence: float = Field(ge=0.0, le=1.0)
    intended_action: str = "NONE"
    action_text: str = ""
    reason: str = ""
    expected_result: str = ""
    needs_reobserve: bool = True
    screenshot_id: str = ""

    @field_validator("intended_action")
    @classmethod
    def _norm_action(cls, v: str) -> str:
        up = (v or "NONE").strip().upper()
        return up if up in VALID_VISUAL_ACTIONS else "NONE"

    @field_validator("center_coordinates")
    @classmethod
    def _validate_center(cls, coords: list[float]) -> list[float]:
        if len(coords) != 2:
            raise ValueError("center_coordinates must contain exactly [cx, cy].")
        cx, cy = float(coords[0]), float(coords[1])
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            raise ValueError(f"Normalized center_coordinates {coords} out of [0, 1] bounds.")
        return [cx, cy]

    @field_validator("bounding_box")
    @classmethod
    def _validate_box(cls, box: list[float]) -> list[float]:
        if len(box) != 4:
            raise ValueError("bounding_box must contain exactly [x0, y0, x1, y1].")
        vals = [float(x) for x in box]
        if any(not (0.0 <= v <= 1.0) for v in vals):
            raise ValueError(f"Normalized bounding_box {box} out of [0, 1] bounds.")
        return vals


@dataclass(frozen=True)
class VisualReasoningOutcome:
    """Validated visual reasoning output bound to a specific ScreenshotArtifact."""

    success: bool
    decision: VisualDecision | None = None
    viewport_x: float = 0.0
    viewport_y: float = 0.0
    provider_name: str = ""
    model_name: str = ""
    duration_ms: int = 0
    error: str = ""
    image_sent: bool = False


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
        return None


class VisualReasoningEngine:
    """Sends real viewport screenshots to a vision-capable AI provider and validates decisions."""

    def __init__(
        self,
        router: Any,
        screenshot_engine: ScreenshotEngine,
        *,
        confidence_threshold: float = 0.55,
    ) -> None:
        self._router = router
        self._screenshots = screenshot_engine
        self._confidence_threshold = max(0.1, min(0.99, float(confidence_threshold)))

    def resolve_vision_provider(self, preferred_provider: str = "auto") -> tuple[str, BaseProvider] | tuple[None, None]:
        """Find an available configured provider that genuinely supports image input."""
        if self._router is None:
            return None, None
        pref = (preferred_provider or "auto").strip().lower()
        candidates: list[str] = []
        if pref and pref != "auto":
            candidates.append(pref)
        for fallback in ("gemini", "ollama", "openai", "groq"):
            if fallback not in candidates:
                candidates.append(fallback)

        for key in candidates:
            try:
                prov = self._router.get_provider(key)
            except Exception:
                continue
            if hasattr(prov, "supports_vision") and prov.supports_vision():
                # Verify credentials exist for cloud providers
                if key in {"gemini", "openai", "groq"} and not getattr(prov, "_api_key", ""):
                    continue
                return key, prov
        return None, None

    def analyze_viewport(
        self,
        *,
        task_objective: str,
        artifact: ScreenshotArtifact,
        dom_summary: str = "",
        previous_action: str = "",
        preferred_provider: str = "auto",
    ) -> VisualReasoningOutcome:
        """Send the actual screenshot image + context to a vision model and validate output."""
        fresh, fresh_msg = self._screenshots.is_fresh(
            artifact.screenshot_id,
            current_url=artifact.url,
            current_tab_id=artifact.tab_id,
        )
        if not fresh:
            return VisualReasoningOutcome(success=False, error=f"Stale screenshot rejected: {fresh_msg}")

        prov_key, provider = self.resolve_vision_provider(preferred_provider)
        if provider is None:
            return VisualReasoningOutcome(
                success=False,
                error="No vision-capable AI provider/model is currently configured or available.",
            )

        raw_bytes = artifact.read_bytes()
        if not raw_bytes:
            return VisualReasoningOutcome(
                success=False,
                error=f"Screenshot file missing or empty at {artifact.file_path}.",
            )

        system_prompt = (
            "You are ZETRO's Visual Perception Engine. Inspect the attached browser viewport screenshot.\n"
            "Return ONLY a single valid JSON object (no prose) with keys:\n"
            '  "observation_summary": "<concise description of what is visible on screen>",\n'
            '  "identified_target": "<name/description of target UI element or empty>",\n'
            '  "dom_selector": "<exact selector from DOM/Accessibility Excerpt if one matches, else empty>",\n'
            '  "target_type": "<search_field|button|link|menu|video_thumbnail|media_control|dialog|navigation_control|text_field|loading_indicator|error_message|login_requirement|none>",\n'
            '  "visible_text": "<exact visible text on or near the target>",\n'
            '  "bounding_box": [x0, y0, x1, y1],\n'
            '  "center_coordinates": [cx, cy],\n'
            '  "confidence": 0.0_to_1.0,\n'
            '  "intended_action": "<CLICK|TYPE|FILL|PRESS_KEY|SCROLL|NAVIGATE|PLAY_MEDIA|WAIT|DONE|LOGIN_REQUIRED|NONE>",\n'
            '  "action_text": "<URL for NAVIGATE, text to type for TYPE/FILL, or key for PRESS_KEY>",\n'
            '  "reason": "<why this target/action advances the task>",\n'
            '  "expected_result": "<what should change after this action>",\n'
            '  "needs_reobserve": true\n'
            "Rules:\n"
            "- ALL coordinates MUST be normalized floats between 0.0 and 1.0 relative to the attached image.\n"
            "- Do NOT fabricate UI elements that are not visible in the screenshot.\n"
            "- If the current page is blank (about:blank) or not on the target website yet, return intended_action='NAVIGATE' with action_text set to the full https:// URL.\n"
            "- For CLICK, TYPE, or FILL, always set identified_target to a non-empty description of the UI element."
        )
        user_prompt = (
            f"Task Objective: {task_objective}\n"
            f"Screenshot ID: {artifact.screenshot_id}\n"
            f"URL: {artifact.url}\n"
            f"Title: {artifact.title}\n"
            f"Viewport: {artifact.viewport_width}x{artifact.viewport_height}\n"
            f"Previous Action: {previous_action or 'None'}\n"
            f"DOM/Accessibility Excerpt:\n{dom_summary[:1800]}"
        )
        img_attach = ImageAttachment(
            mime_type="image/png",
            data_bytes=raw_bytes,
            file_path=artifact.file_path,
        )
        t0 = time.monotonic()
        try:
            resp = provider.generate(
                [
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=user_prompt, images=(img_attach,)),
                ]
            )
        except ProviderError as exc:
            return VisualReasoningOutcome(
                success=False,
                provider_name=prov_key or "",
                model_name=provider.model,
                duration_ms=int((time.monotonic() - t0) * 1000),
                error=str(exc),
                image_sent=True,
            )
        except Exception as exc:
            return VisualReasoningOutcome(
                success=False,
                provider_name=prov_key or "",
                model_name=provider.model,
                duration_ms=int((time.monotonic() - t0) * 1000),
                error=f"Vision model call failed ({type(exc).__name__}): {exc}",
                image_sent=True,
            )

        dur_ms = int((time.monotonic() - t0) * 1000)
        parsed = _extract_json_dict(resp.content)
        if parsed is None:
            return VisualReasoningOutcome(
                success=False,
                provider_name=resp.provider,
                model_name=resp.model,
                duration_ms=dur_ms,
                error="Vision model did not return valid structured JSON.",
                image_sent=True,
            )

        parsed["screenshot_id"] = artifact.screenshot_id
        try:
            decision = VisualDecision.model_validate(parsed)
        except Exception as exc:
            return VisualReasoningOutcome(
                success=False,
                provider_name=resp.provider,
                model_name=resp.model,
                duration_ms=dur_ms,
                error=f"Invalid visual decision schema: {exc}",
                image_sent=True,
            )

        if decision.intended_action in {"CLICK", "TYPE", "FILL"} and not decision.identified_target.strip():
            fallback_target = (
                decision.visible_text.strip()
                or decision.dom_selector.strip()
                or (decision.target_type.strip() if decision.target_type.strip() not in ("", "none") else "")
            )
            if not fallback_target and decision.intended_action == "CLICK" and decision.center_coordinates != [0.5, 0.5]:
                fallback_target = f"viewport target ({decision.center_coordinates[0]:.2f}, {decision.center_coordinates[1]:.2f})"
            if fallback_target:
                decision = decision.model_copy(update={"identified_target": fallback_target})
            else:
                return VisualReasoningOutcome(
                    success=False,
                    decision=decision,
                    provider_name=resp.provider,
                    model_name=resp.model,
                    duration_ms=dur_ms,
                    error="Rejected visual action with missing identified_target.",
                    image_sent=True,
                )

        if decision.intended_action in {"CLICK", "TYPE", "FILL"} and decision.confidence < self._confidence_threshold:
            return VisualReasoningOutcome(
                success=False,
                decision=decision,
                provider_name=resp.provider,
                model_name=resp.model,
                duration_ms=dur_ms,
                error=(
                    f"Low-confidence visual decision ({decision.confidence:.2f} < {self._confidence_threshold:.2f}) "
                    f"for target '{decision.identified_target}'."
                ),
                image_sent=True,
            )

        # Convert normalized [0..1] coordinates into validated viewport pixels
        vx = round(decision.center_coordinates[0] * float(artifact.viewport_width), 1)
        vy = round(decision.center_coordinates[1] * float(artifact.viewport_height), 1)
        return VisualReasoningOutcome(
            success=True,
            decision=decision,
            viewport_x=vx,
            viewport_y=vy,
            provider_name=resp.provider,
            model_name=resp.model,
            duration_ms=dur_ms,
            image_sent=True,
        )


def run_visual_step_loop(
    engine: Any,
    reasoner: VisualReasoningEngine,
    *,
    task_objective: str,
    max_iterations: int = 5,
    timeout_s: float = 45.0,
    preferred_provider: str = "auto",
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute the Phase 7 closed-loop visual observe-act-verify cycle."""
    cancel_evt = cancel_event or threading.Event()
    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    prev_action = ""

    for idx in range(1, max(1, min(max_iterations, 12)) + 1):
        if cancel_evt.is_set():
            return {"status": "CANCELLED", "steps": history}
        if (time.monotonic() - t0) > timeout_s:
            return {"status": "TIMEOUT", "error": f"Visual loop timed out after {timeout_s}s.", "steps": history}

        obs = engine.observe_page(include_vision=True, run_ocr=False)
        art = engine.screenshot_engine.latest
        if art is None:
            return {"status": "FAILED", "error": "Screenshot capture unavailable.", "steps": history}

        dom_brief = "\n".join(
            f"- [{el.get('concept')}] text={el.get('accessible_name')!r} label={el.get('label')!r} placeholder={el.get('placeholder')!r} selector={el.get('selector')!r} pos=({el.get('x')},{el.get('y')})"
            for el in (obs.get("elements") or [])[:25]
        )
        vr = reasoner.analyze_viewport(
            task_objective=task_objective,
            artifact=art,
            dom_summary=dom_brief,
            previous_action=prev_action,
            preferred_provider=preferred_provider,
        )
        if not vr.success or vr.decision is None:
            history.append({"iter": idx, "error": vr.error, "duration_ms": vr.duration_ms})
            return {"status": "FAILED", "error": vr.error, "steps": history}

        dec = vr.decision
        step_rec: dict[str, Any] = {
            "iter": idx,
            "screenshot_id": art.screenshot_id,
            "action": dec.intended_action,
            "target": dec.identified_target,
            "dom_selector": dec.dom_selector,
            "vx": vr.viewport_x,
            "vy": vr.viewport_y,
            "confidence": dec.confidence,
            "vision_ms": vr.duration_ms,
            "model": vr.model_name,
        }
        if dec.intended_action in {"DONE", "LOGIN_REQUIRED"}:
            history.append(step_rec)
            return {
                "status": "COMPLETED" if dec.intended_action == "DONE" else "LOGIN_REQUIRED",
                "steps": history,
                "summary": dec.observation_summary,
                "url": art.url,
                "title": art.title,
            }

        # Hybrid execution: move visible ZETRO pointer & prefer DOM/AX selector when valid, else coordinate fallback
        if dec.intended_action == "CLICK":
            engine.move_pointer(vr.viewport_x, vr.viewport_y)
            clicked = False
            for cand in (dec.dom_selector, dec.visible_text, dec.identified_target):
                if cand and cand.strip():
                    try:
                        engine.click(cand.strip())
                        clicked = True
                        break
                    except Exception:
                        continue
            if not clicked:
                engine.click_at(vr.viewport_x, vr.viewport_y)
        elif dec.intended_action in {"TYPE", "FILL"}:
            engine.move_pointer(vr.viewport_x, vr.viewport_y)
            focused = False
            for cand in (dec.dom_selector, dec.identified_target):
                if cand and cand.strip():
                    try:
                        engine.click(cand.strip())
                        focused = True
                        break
                    except Exception:
                        continue
            if not focused:
                engine.click_at(vr.viewport_x, vr.viewport_y)
            engine.type_text("", dec.action_text or "", clear_first=(dec.intended_action == "FILL"))
        elif dec.intended_action == "PRESS_KEY":
            engine.press_key(dec.action_text or "Enter")
        elif dec.intended_action == "SCROLL":
            engine.scroll(direction="down", amount=550)
        elif dec.intended_action == "NAVIGATE":
            from browser.security import validate_browser_url

            raw_nav = (dec.action_text or dec.identified_target or "").strip()
            clean_nav = validate_browser_url(raw_nav)
            engine.navigate(clean_nav)
        elif dec.intended_action == "WAIT":
            time.sleep(1.2)
        elif dec.intended_action == "PLAY_MEDIA":
            engine.play_media(timeout_ms=5000)

        # Capture post-action screenshot to verify outcome
        verify_art = engine.capture_viewport_screenshot(action_step=f"verify_{dec.intended_action.lower()}")
        step_rec["verify_screenshot_id"] = verify_art.screenshot_id
        step_rec["verified_url"] = verify_art.url
        history.append(step_rec)
        prev_action = f"{dec.intended_action}({dec.identified_target}) -> {verify_art.url}"

    return {"status": "COMPLETED", "steps": history}
