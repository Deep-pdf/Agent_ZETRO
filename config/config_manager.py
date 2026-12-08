"""Unified, authoritative persistent configuration service for ZETRO.

Stores non-secret application, provider, voice, permission, task, and UI settings
in a user-specific location outside the project directory (`%APPDATA%\\ZETRO\\config.json`
on Windows) with atomic writes, backups, corruption recovery, migration from legacy
`memory/preferences.json` / `.env`, and live change notifications.

API keys are NEVER written to `config.json`; they remain in the OS credential store
(`CredentialManager`) or legacy `.env` environment variables.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable

from config.settings import BASE_DIR, Settings, TaskSettings, VALID_PROVIDERS, get_settings
from interface.theme import ThemeConfig
from security.credential_manager import CredentialManager, SecureStorageError, redact_secrets
from security.permissions import PermissionMode
from voice.config import VoiceSettings

CONFIG_SCHEMA_VERSION = 2

_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = ("api_key", "secret", "token", "password")


def default_config_path() -> Path:
    """Return the user-specific configuration file path outside the project directory."""
    if os.name == "nt":
        appdata = os.getenv("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        return (base / "ZETRO" / "config.json").resolve()
    xdg = os.getenv("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return (base / "zetro" / "config.json").resolve()


@dataclass
class BrowserConfigSettings:
    """Persistent non-secret browser & agent pointer configuration."""

    browser_enabled: bool = True
    browser_executable: str = ""
    browser_startup_mode: str = "on_demand"  # "on_demand" | "auto_start"
    visible_browser_enabled: bool = True
    agent_pointer_enabled: bool = True
    pointer_animation_speed: str = "normal"  # "slow" | "normal" | "fast"
    screenshot_refresh_interval_ms: int = 1500
    navigation_timeout_ms: int = 12000
    default_browser_session: str = "persistent"
    download_directory: str = ""
    selected_browser: str = "chrome_profile"
    profile_dir: str = "Profile 2"
    cdp_url: str = ""
    vision_enabled: bool = True
    ocr_enabled: bool = True
    vision_provider: str = "auto"
    vision_model: str = ""
    screenshot_quality: str = "high"
    max_image_width: int = 1280
    max_image_height: int = 800
    vision_timeout_s: float = 20.0
    confidence_threshold: float = 0.55
    show_click_effects: bool = True
    show_pointer_trail: bool = True


@dataclass
class ProviderConfigEntry:
    """Persistent non-secret configuration and last known state for one AI provider."""

    enabled: bool = True
    selected_model: str = ""
    base_url: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    last_connection_status: str = "NOT CONFIGURED"
    last_checked_at: str = ""
    fallback_provider: str = ""
    supports_tools: bool = True


def _default_providers_map(base_settings: Settings) -> dict[str, dict[str, Any]]:
    return {
        "gemini": asdict(
            ProviderConfigEntry(
                enabled=True,
                selected_model=base_settings.gemini_model or "gemini-2.5-flash",
                supports_tools=True,
            )
        ),
        "openai": asdict(
            ProviderConfigEntry(
                enabled=True,
                selected_model=base_settings.openai_model or "gpt-4o-mini",
                base_url="https://api.openai.com/v1",
                supports_tools=True,
            )
        ),
        "groq": asdict(
            ProviderConfigEntry(
                enabled=True,
                selected_model=base_settings.groq_model or "llama-3.3-70b-versatile",
                base_url="https://api.groq.com/openai/v1",
                supports_tools=True,
            )
        ),
        "ollama": asdict(
            ProviderConfigEntry(
                enabled=True,
                selected_model=base_settings.ollama_model or "llama3.2",
                base_url=base_settings.ollama_base_url or "http://localhost:11434",
                supports_tools=True,
            )
        ),
        "openrouter": asdict(
            ProviderConfigEntry(
                enabled=False,
                selected_model="openrouter/auto",
                base_url="https://openrouter.ai/api/v1",
                supports_tools=False,
            )
        ),
        "deepseek": asdict(
            ProviderConfigEntry(
                enabled=False,
                selected_model="deepseek-chat",
                base_url="https://api.deepseek.com",
                supports_tools=False,
            )
        ),
        "glm": asdict(
            ProviderConfigEntry(
                enabled=False,
                selected_model="glm-4",
                base_url="https://open.bigmodel.cn/api/paas/v4",
                supports_tools=False,
            )
        ),
        "cohere": asdict(
            ProviderConfigEntry(
                enabled=False,
                selected_model="command-r-plus",
                base_url="https://api.cohere.com/v2",
                supports_tools=False,
            )
        ),
    }


def _strip_secrets_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            low_k = str(k).lower()
            if any(tok in low_k for tok in _SECRET_KEY_SUBSTRINGS):
                continue
            cleaned[k] = _strip_secrets_recursive(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_secrets_recursive(item) for item in obj]
    if isinstance(obj, str):
        return redact_secrets(obj)
    return obj


class ConfigManager:
    """Single authoritative persistent configuration service for ZETRO."""

    def __init__(
        self,
        config_path: Path | None = None,
        legacy_prefs_path: Path | None = None,
        env_file: Path | None = None,
        credential_manager: CredentialManager | None = None,
        use_keyring: bool = True,
    ) -> None:
        self._path = (config_path or default_config_path()).resolve()
        self._backup_path = self._path.with_suffix(".json.bak")
        self._legacy_prefs_path = (
            legacy_prefs_path
            if legacy_prefs_path is not None
            else (BASE_DIR / "memory" / "preferences.json")
        )
        self._env_file = env_file
        self._credentials = credential_manager
        self._use_keyring = use_keyring
        self._lock = threading.RLock()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._logger = logging.getLogger("zetro.config")
        self._recovered_from_backup = False
        self._data: dict[str, Any] = self._load_or_initialize()

    @property
    def config_path(self) -> Path:
        return self._path

    @property
    def backup_path(self) -> Path:
        return self._backup_path

    @property
    def recovered_from_backup(self) -> bool:
        return self._recovered_from_backup

    @property
    def last_saved_at(self) -> str:
        with self._lock:
            return str(self._data.get("last_saved_at", ""))

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify_listeners(self) -> None:
        with self._lock:
            snapshot = json.loads(json.dumps(self._data))
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(snapshot)
            except Exception as exc:
                self._logger.warning("Config listener failed (%s): %s", type(exc).__name__, exc)

    def _build_default_dict(self) -> dict[str, Any]:
        env_settings = get_settings(env_file=self._env_file, use_keyring=False)
        voice_defaults = asdict(VoiceSettings())
        voice_defaults["continuous_listening_enabled"] = False
        theme_defaults = asdict(ThemeConfig())
        return {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "active_provider": env_settings.provider,
            "free_mode_only": env_settings.free_mode_only,
            "disabled_providers": list(env_settings.disabled_providers),
            "providers": _default_providers_map(env_settings),
            "voice": voice_defaults,
            "permissions": {
                "mode": PermissionMode.PARTIAL_PERMISSION,
                "allowed_dirs": [str(d) for d in env_settings.allowed_dirs],
            },
            "theme": theme_defaults,
            "tasks": asdict(TaskSettings()),
            "browser": asdict(BrowserConfigSettings()),
            "ui": {"window_width": 1240, "window_height": 800},
            "last_saved_at": "",
        }

    def _migrate_legacy_preferences(self, base: dict[str, Any]) -> dict[str, Any]:
        """Migrate valid settings from legacy `memory/preferences.json` without losing user choices."""
        if not self._legacy_prefs_path.is_file():
            return base
        try:
            legacy = json.loads(self._legacy_prefs_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return base
        if not isinstance(legacy, dict):
            return base

        if isinstance(legacy.get("provider"), str) and legacy["provider"].strip():
            base["active_provider"] = legacy["provider"].strip().lower()
        if "free_mode_only" in legacy:
            base["free_mode_only"] = bool(legacy["free_mode_only"])
        if isinstance(legacy.get("disabled_providers"), list):
            base["disabled_providers"] = [
                str(p).strip().lower() for p in legacy["disabled_providers"] if str(p).strip()
            ]

        for p_key, field_name in (
            ("gemini", "gemini_model"),
            ("openai", "openai_model"),
            ("groq", "groq_model"),
            ("ollama", "ollama_model"),
        ):
            val = legacy.get(field_name)
            if isinstance(val, str) and val.strip():
                base["providers"].setdefault(p_key, {})["selected_model"] = val.strip()

        if isinstance(legacy.get("voice"), dict):
            for k, v in legacy["voice"].items():
                if k in base["voice"]:
                    base["voice"][k] = v
            base["voice"]["continuous_listening_enabled"] = False

        if isinstance(legacy.get("permissions"), dict):
            perms = legacy["permissions"]
            mode = PermissionMode.normalize(str(perms.get("mode", base["permissions"]["mode"])))
            if mode in PermissionMode.ALL_MODES:
                base["permissions"]["mode"] = mode
            raw_dirs = perms.get("allowed_dirs")
            if isinstance(raw_dirs, list) and raw_dirs:
                base["permissions"]["allowed_dirs"] = [str(d) for d in raw_dirs if str(d).strip()]

        return base

    def _merge_with_defaults(self, loaded: dict[str, Any]) -> dict[str, Any]:
        """Upgrade older/partial config dicts while preserving all valid user settings."""
        merged = self._build_default_dict()
        cleaned = _strip_secrets_recursive(loaded)
        if not isinstance(cleaned, dict):
            return merged

        if isinstance(cleaned.get("active_provider"), str) and cleaned["active_provider"].strip():
            merged["active_provider"] = cleaned["active_provider"].strip().lower()
        if "free_mode_only" in cleaned:
            merged["free_mode_only"] = bool(cleaned["free_mode_only"])
        if isinstance(cleaned.get("disabled_providers"), list):
            merged["disabled_providers"] = [
                str(p).strip().lower() for p in cleaned["disabled_providers"] if str(p).strip()
            ]

        if isinstance(cleaned.get("providers"), dict):
            for pid, pdata in cleaned["providers"].items():
                if not isinstance(pdata, dict):
                    continue
                target = merged["providers"].setdefault(pid, asdict(ProviderConfigEntry()))
                for k, v in pdata.items():
                    if k in target:
                        target[k] = v

        for section in ("voice", "permissions", "theme", "tasks", "browser", "ui"):
            if isinstance(cleaned.get(section), dict):
                for k, v in cleaned[section].items():
                    if k in merged[section]:
                        merged[section][k] = v

        # Privacy invariant: continuous listening always starts OFF
        merged["voice"]["continuous_listening_enabled"] = False
        merged["schema_version"] = CONFIG_SCHEMA_VERSION
        if isinstance(cleaned.get("last_saved_at"), str):
            merged["last_saved_at"] = cleaned["last_saved_at"]
        return merged

    def _read_json_file(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError) as exc:
            self._logger.warning("Failed reading config %s (%s)", path, exc)
            return None

    def _load_or_initialize(self) -> dict[str, Any]:
        if self._path.is_file():
            parsed = self._read_json_file(self._path)
            if parsed is not None:
                return self._merge_with_defaults(parsed)
            # Corrupted config.json -> recover from backup if available
            bak = self._read_json_file(self._backup_path)
            if bak is not None:
                self._recovered_from_backup = True
                self._logger.warning("Recovered ZETRO configuration from backup: %s", self._backup_path)
                recovered = self._merge_with_defaults(bak)
                self._write_atomic(recovered)
                return recovered

        migrated = self._migrate_legacy_preferences(self._build_default_dict())
        self._write_atomic(migrated)
        return migrated

    def _write_atomic(self, payload: dict[str, Any]) -> None:
        """Atomically write `payload` to `self._path` with `.bak` backup and read-back verification."""
        sanitized = _strip_secrets_recursive(payload)
        sanitized["schema_version"] = CONFIG_SCHEMA_VERSION
        sanitized["last_saved_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.is_file():
            existing_valid = self._read_json_file(self._path)
            if existing_valid is not None:
                try:
                    tmp_bak = self._backup_path.with_suffix(".bak.tmp")
                    tmp_bak.write_text(json.dumps(existing_valid, indent=2), encoding="utf-8")
                    os.replace(tmp_bak, self._backup_path)
                except OSError:
                    pass

        serialized = json.dumps(sanitized, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._path.parent),
            prefix="zetro_cfg_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self._path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass

        # Read-back verification
        verify = self._read_json_file(self._path)
        if verify is None:
            raise RuntimeError(f"Configuration persistence verification failed at {self._path}")
        payload["last_saved_at"] = verify.get("last_saved_at", sanitized["last_saved_at"])

    def reload(self) -> dict[str, Any]:
        """Reload configuration from disk and notify listeners."""
        with self._lock:
            self._data = self._load_or_initialize()
            snap = json.loads(json.dumps(self._data))
        self._notify_listeners()
        return snap

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def _resolve_api_key(self, provider_id: str, env_var: str) -> str | None:
        env_val = os.getenv(env_var) or None
        if not self._use_keyring:
            return env_val
        try:
            cm = self._credentials if self._credentials is not None else CredentialManager()
            return cm.get_credential(provider_id, env_fallback=env_val)
        except SecureStorageError:
            return env_val

    def to_settings(self) -> Settings:
        """Build an authoritative runtime `Settings` object combining saved config + OS secrets."""
        env_base = get_settings(env_file=self._env_file, use_keyring=False)
        with self._lock:
            providers = self._data.get("providers", {})
            active_provider = str(self._data.get("active_provider", env_base.provider)).strip().lower()
            free_mode = bool(self._data.get("free_mode_only", env_base.free_mode_only))
            disabled = tuple(self._data.get("disabled_providers", []))
            gemini_model = str(providers.get("gemini", {}).get("selected_model", "")).strip()
            openai_model = str(providers.get("openai", {}).get("selected_model", env_base.openai_model)).strip() or env_base.openai_model
            groq_model = str(providers.get("groq", {}).get("selected_model", env_base.groq_model)).strip() or env_base.groq_model
            ollama_model = str(providers.get("ollama", {}).get("selected_model", env_base.ollama_model)).strip() or env_base.ollama_model
            ollama_url = str(providers.get("ollama", {}).get("base_url", env_base.ollama_base_url)).strip() or env_base.ollama_base_url

        return replace(
            env_base,
            provider=active_provider,
            gemini_api_key=self._resolve_api_key("gemini", "GEMINI_API_KEY"),
            gemini_model=gemini_model,
            openai_api_key=self._resolve_api_key("openai", "OPENAI_API_KEY"),
            openai_model=openai_model,
            groq_api_key=self._resolve_api_key("groq", "GROQ_API_KEY"),
            groq_model=groq_model,
            ollama_base_url=ollama_url,
            ollama_model=ollama_model,
            free_mode_only=free_mode,
            disabled_providers=disabled,
        )

    def to_theme_config(self) -> ThemeConfig:
        with self._lock:
            t = self._data.get("theme", {})
            return ThemeConfig(
                preset=str(t.get("preset", "phosphor_green")),
                brightness=int(t.get("brightness", 100)),
                crt_effects_enabled=bool(t.get("crt_effects_enabled", True)),
                scanline_intensity=int(t.get("scanline_intensity", 35)),
                flicker_enabled=bool(t.get("flicker_enabled", False)),
                typing_animation_enabled=bool(t.get("typing_animation_enabled", True)),
                sound_effects_enabled=bool(t.get("sound_effects_enabled", True)),
            )

    def to_voice_settings(self) -> VoiceSettings:
        defaults = VoiceSettings()
        with self._lock:
            v = self._data.get("voice", {})
        return VoiceSettings(
            voice_enabled=bool(v.get("voice_enabled", defaults.voice_enabled)),
            tts_enabled=bool(v.get("tts_enabled", defaults.tts_enabled)),
            stt_language=str(v.get("stt_language", defaults.stt_language)),
            stt_model=str(v.get("stt_model", defaults.stt_model)),
            performance_mode=str(v.get("performance_mode", defaults.performance_mode)),
            tts_voice=str(v.get("tts_voice", defaults.tts_voice)),
            speech_speed=float(v.get("speech_speed", defaults.speech_speed)),
            speech_volume=float(v.get("speech_volume", defaults.speech_volume)),
            microphone_device=str(v.get("microphone_device", defaults.microphone_device)),
            input_sensitivity=float(v.get("input_sensitivity", defaults.input_sensitivity)),
            noise_suppression_enabled=bool(v.get("noise_suppression_enabled", defaults.noise_suppression_enabled)),
            context_correction_enabled=bool(v.get("context_correction_enabled", defaults.context_correction_enabled)),
            transcript_preview_enabled=bool(v.get("transcript_preview_enabled", defaults.transcript_preview_enabled)),
            confidence_threshold=float(v.get("confidence_threshold", defaults.confidence_threshold)),
            custom_vocabulary=tuple(str(x) for x in v.get("custom_vocabulary", []) if str(x).strip()),
            continuous_listening_enabled=False,
        )

    def to_permission_settings(self, default_dirs: tuple[Path, ...]) -> tuple[str, tuple[Path, ...]]:
        with self._lock:
            p = self._data.get("permissions", {})
            mode = PermissionMode.normalize(str(p.get("mode", PermissionMode.PARTIAL_PERMISSION)))
            if mode not in PermissionMode.ALL_MODES:
                mode = PermissionMode.PARTIAL_PERMISSION
            raw_dirs = p.get("allowed_dirs") or []
            dirs = tuple(Path(str(d)).expanduser().resolve() for d in raw_dirs if str(d).strip())
            return mode, (dirs if dirs else default_dirs)

    def to_task_settings(self) -> TaskSettings:
        defaults = TaskSettings()
        with self._lock:
            t = self._data.get("tasks", {})
        return TaskSettings(
            autonomous_planning_enabled=bool(
                t.get("autonomous_planning_enabled", defaults.autonomous_planning_enabled)
            ),
            max_steps=max(1, min(20, int(t.get("max_steps", defaults.max_steps)))),
            max_recovery_attempts=max(
                0, min(5, int(t.get("max_recovery_attempts", defaults.max_recovery_attempts)))
            ),
            max_execution_duration_s=max(
                10, int(t.get("max_execution_duration_s", defaults.max_execution_duration_s))
            ),
            require_bulk_approval=bool(
                t.get("require_bulk_approval", defaults.require_bulk_approval)
            ),
            allow_safe_retries=bool(t.get("allow_safe_retries", defaults.allow_safe_retries)),
            resume_interrupted_tasks=bool(
                t.get("resume_interrupted_tasks", defaults.resume_interrupted_tasks)
            ),
            prefer_local_planning=bool(
                t.get("prefer_local_planning", defaults.prefer_local_planning)
            ),
            task_log_level=str(t.get("task_log_level", defaults.task_log_level)).upper()
            or "INFO",
        )

    def to_ui_geometry(self) -> tuple[int, int]:
        with self._lock:
            ui = self._data.get("ui", {})
            w = max(900, int(ui.get("window_width", 1240)))
            h = max(600, int(ui.get("window_height", 800)))
            return w, h

    def get_provider_model(self, provider: str) -> str:
        pid = provider.strip().lower()
        with self._lock:
            return str(self._data.get("providers", {}).get(pid, {}).get("selected_model", "")).strip()

    def set_provider(self, provider: str) -> None:
        cleaned = provider.strip().lower()
        if cleaned not in VALID_PROVIDERS:
            raise ValueError(f"Unsupported provider '{provider}'.")
        canonical = {"cloud": "openai", "local": "ollama"}.get(cleaned, cleaned)
        with self._lock:
            self._data["active_provider"] = canonical
            self._write_atomic(self._data)
        self._notify_listeners()

    def set_model(self, provider: str, model_id: str) -> None:
        pid = {"cloud": "openai", "local": "ollama"}.get(provider.strip().lower(), provider.strip().lower())
        cleaned_model = model_id.strip()
        if not cleaned_model:
            raise ValueError("Model ID cannot be empty.")
        with self._lock:
            entry = self._data["providers"].setdefault(pid, asdict(ProviderConfigEntry()))
            entry["selected_model"] = cleaned_model
            self._write_atomic(self._data)
        self._notify_listeners()

    def set_provider_status(self, provider: str, status: str, checked_at: str = "") -> None:
        pid = provider.strip().lower()
        ts = checked_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            entry = self._data["providers"].setdefault(pid, asdict(ProviderConfigEntry()))
            entry["last_connection_status"] = status
            entry["last_checked_at"] = ts
            self._write_atomic(self._data)

    def save_from_settings(
        self,
        settings: Settings,
        theme: ThemeConfig | None = None,
        voice: VoiceSettings | None = None,
        permission_mode: str | None = None,
        allowed_dirs: tuple[Path, ...] | None = None,
        task_settings: TaskSettings | None = None,
    ) -> None:
        """Persist Settings (and optional Theme/Voice/Permissions) atomically and notify listeners."""
        with self._lock:
            self._data["active_provider"] = settings.provider.strip().lower()
            self._data["free_mode_only"] = bool(settings.free_mode_only)
            self._data["disabled_providers"] = list(settings.disabled_providers)
            providers = self._data["providers"]
            providers.setdefault("gemini", asdict(ProviderConfigEntry()))["selected_model"] = settings.gemini_model
            providers.setdefault("openai", asdict(ProviderConfigEntry()))["selected_model"] = settings.openai_model
            providers.setdefault("groq", asdict(ProviderConfigEntry()))["selected_model"] = settings.groq_model
            providers.setdefault("ollama", asdict(ProviderConfigEntry()))["selected_model"] = settings.ollama_model
            providers["ollama"]["base_url"] = settings.ollama_base_url

            for pid in ("gemini", "openai", "groq", "ollama"):
                providers[pid]["enabled"] = pid not in settings.disabled_providers

            if theme is not None:
                self._data["theme"] = asdict(theme)
            if voice is not None:
                v_dict = asdict(voice)
                v_dict["continuous_listening_enabled"] = False
                self._data["voice"] = v_dict
            if permission_mode is not None and allowed_dirs is not None:
                self._data["permissions"] = {
                    "mode": PermissionMode.normalize(permission_mode),
                    "allowed_dirs": [str(d) for d in allowed_dirs],
                }
            if task_settings is not None:
                self._data["tasks"] = asdict(task_settings)
            self._write_atomic(self._data)
        self._notify_listeners()

    def to_browser_settings(self) -> BrowserConfigSettings:
        with self._lock:
            b = self._data.get("browser", {})
        defaults = BrowserConfigSettings()
        speed = str(b.get("pointer_animation_speed", defaults.pointer_animation_speed)).strip().lower()
        if speed not in {"slow", "normal", "fast"}:
            speed = defaults.pointer_animation_speed
        startup = str(b.get("browser_startup_mode", defaults.browser_startup_mode)).strip().lower()
        if startup not in {"on_demand", "auto_start"}:
            startup = defaults.browser_startup_mode
        return BrowserConfigSettings(
            browser_enabled=bool(b.get("browser_enabled", defaults.browser_enabled)),
            browser_executable=str(b.get("browser_executable", defaults.browser_executable)).strip(),
            browser_startup_mode=startup,
            visible_browser_enabled=bool(b.get("visible_browser_enabled", defaults.visible_browser_enabled)),
            agent_pointer_enabled=bool(b.get("agent_pointer_enabled", defaults.agent_pointer_enabled)),
            pointer_animation_speed=speed,
            screenshot_refresh_interval_ms=max(
                400, min(15000, int(b.get("screenshot_refresh_interval_ms", defaults.screenshot_refresh_interval_ms)))
            ),
            navigation_timeout_ms=max(
                2000, min(60000, int(b.get("navigation_timeout_ms", defaults.navigation_timeout_ms)))
            ),
            default_browser_session=str(
                b.get("default_browser_session", defaults.default_browser_session)
            ).strip()
            or "isolated",
            download_directory=str(b.get("download_directory", defaults.download_directory)).strip(),
            selected_browser=str(b.get("selected_browser", defaults.selected_browser)).strip().lower() or "chrome_profile",
            profile_dir=str(b.get("profile_dir", defaults.profile_dir)).strip() or "Profile 2",
            cdp_url=str(b.get("cdp_url", defaults.cdp_url)).strip(),
            vision_enabled=bool(b.get("vision_enabled", defaults.vision_enabled)),
            ocr_enabled=bool(b.get("ocr_enabled", defaults.ocr_enabled)),
            vision_provider=str(b.get("vision_provider", defaults.vision_provider)).strip().lower() or "auto",
            vision_model=str(b.get("vision_model", defaults.vision_model)).strip(),
            screenshot_quality=str(b.get("screenshot_quality", defaults.screenshot_quality)).strip().lower() or "high",
            max_image_width=max(480, min(1920, int(b.get("max_image_width", defaults.max_image_width)))),
            max_image_height=max(360, min(1200, int(b.get("max_image_height", defaults.max_image_height)))),
            vision_timeout_s=max(5.0, min(60.0, float(b.get("vision_timeout_s", defaults.vision_timeout_s)))),
            confidence_threshold=max(0.1, min(0.99, float(b.get("confidence_threshold", defaults.confidence_threshold)))),
            show_click_effects=bool(b.get("show_click_effects", defaults.show_click_effects)),
            show_pointer_trail=bool(b.get("show_pointer_trail", defaults.show_pointer_trail)),
        )

    def save_browser_settings(self, cfg: BrowserConfigSettings) -> None:
        with self._lock:
            self._data["browser"] = asdict(cfg)
            self._write_atomic(self._data)
        self._notify_listeners()

    def save_ui_geometry(self, width: int, height: int) -> None:
        with self._lock:
            self._data["ui"] = {"window_width": int(width), "window_height": int(height)}
            self._write_atomic(self._data)

    def validate(self) -> list[str]:
        return self.to_settings().validate()

    def reset_to_defaults(self) -> dict[str, Any]:
        with self._lock:
            self._data = self._build_default_dict()
            self._write_atomic(self._data)
            snap = json.loads(json.dumps(self._data))
        self._notify_listeners()
        return snap

    def export_config(self, dest_path: Path) -> Path:
        """Export non-secret configuration to `dest_path`."""
        with self._lock:
            safe_copy = _strip_secrets_recursive(self._data)
        dest = Path(dest_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(safe_copy, indent=2), encoding="utf-8")
        return dest

    def import_config(self, src_path: Path) -> dict[str, Any]:
        """Import non-secret configuration from `src_path`, stripping any secret fields."""
        raw = json.loads(Path(src_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Imported configuration must be a JSON object.")
        with self._lock:
            self._data = self._merge_with_defaults(raw)
            self._write_atomic(self._data)
            snap = json.loads(json.dumps(self._data))
        self._notify_listeners()
        return snap
