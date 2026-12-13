"""Image generation, editing, local history, and free-allocation safeguards."""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests
from PIL import Image, UnidentifiedImageError

from memory.config_manager import BASE_DIR

MODEL_ID = "@cf/black-forest-labs/flux-2-klein-4b"
MODEL_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
MODEL_DOCS = "https://developers.cloudflare.com/workers-ai/models/flux-2-klein-4b/"
PRICING_DOCS = "https://developers.cloudflare.com/workers-ai/platform/pricing/"
FREE_DAILY_NEURONS = 10_000
LOCAL_DAILY_NEURON_BUDGET = 9_000
MAX_REFERENCES = 4
MAX_REFERENCE_BYTES = 20 * 1024 * 1024
MAX_RESULT_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
_LOG = logging.getLogger(__name__)


class ImageStudioError(Exception):
    """A user-safe image-studio failure."""


class QuotaLimitError(ImageStudioError):
    """The local conservative budget would be exceeded."""


class ProviderError(ImageStudioError):
    """Cloudflare rejected or could not complete the request."""


def _utc_day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _image_tiles(width: int, height: int) -> int:
    return math.ceil(width / 512) * math.ceil(height / 512)


def estimate_neurons(
    width: int,
    height: int,
    reference_sizes: list[tuple[int, int]],
) -> int:
    """Estimate this app's usage; Cloudflare's account-wide balance is unknown."""
    outputs = _image_tiles(width, height)
    inputs = sum(_image_tiles(w, h) for w, h in reference_sizes)
    return math.ceil(26.05 * outputs + 5.37 * inputs)


def _safe_prompt(value: object, *, required: bool = True) -> str:
    prompt = " ".join(str(value or "").split())
    if required and not prompt:
        raise ImageStudioError("Please provide a description for the image.")
    if len(prompt) > 4000:
        raise ImageStudioError("Image prompts must be 4,000 characters or fewer.")
    return prompt


class ImageStudioManager:
    """Owns one in-flight request and an isolated local image library."""

    def __init__(self, base_dir: Path | None = None):
        root = Path(base_dir or BASE_DIR)
        self.store_dir = root / "memory" / "image_studio"
        self.generated_dir = self.store_dir / "generated"
        self.edited_dir = self.store_dir / "edited"
        self.thumbnail_dir = self.store_dir / "thumbnails"
        self.references_dir = self.store_dir / "references"
        self.database = self.store_dir / "history.sqlite3"
        self._lock = threading.RLock()
        self._db_init_lock = threading.Lock()
        self._db_initialized = False
        self._active = False
        self._cancel_event: threading.Event | None = None

    def _connect(self) -> sqlite3.Connection:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.database), timeout=10)
        conn.row_factory = sqlite3.Row
        if not self._db_initialized:
            with self._db_init_lock:
                if not self._db_initialized:
                    try:
                        conn.execute("PRAGMA journal_mode=WAL")
                        conn.executescript(
                            """
            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                original_prompt TEXT NOT NULL,
                enhanced_prompt TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                image_type TEXT NOT NULL,
                file_path TEXT,
                thumbnail_path TEXT,
                reference_paths TEXT NOT NULL,
                parent_id TEXT,
                status TEXT NOT NULL,
                error TEXT,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                seed INTEGER,
                estimated_neurons INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS images_created_at ON images(created_at DESC);
            CREATE TABLE IF NOT EXISTS daily_usage (
                utc_day TEXT PRIMARY KEY,
                estimated_neurons INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS studio_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS image_references (
                id TEXT PRIMARY KEY,
                chat_id INTEGER NOT NULL,
                source_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS image_references_chat
                ON image_references(chat_id, created_at DESC);
            """
                        )
                        columns = {
                            row["name"] for row in conn.execute("PRAGMA table_info(images)")
                        }
                        if "thumbnail_path" not in columns:
                            conn.execute("ALTER TABLE images ADD COLUMN thumbnail_path TEXT")
                        self._db_initialized = True
                    except Exception:
                        conn.close()
                        raise
        return conn

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        item = dict(row)
        try:
            item["reference_paths"] = json.loads(item["reference_paths"])
        except (TypeError, ValueError):
            item["reference_paths"] = []
        return item

    def history(self, limit: int = 100) -> list[dict]:
        limit = max(1, min(int(limit), 500))
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM images WHERE status = 'complete' "
                "ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_image(self, image_id: str) -> dict | None:
        if not image_id:
            return None
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return self._row_to_dict(row)

    def selected_image(self) -> dict | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM studio_state WHERE key = 'selected_image_id'"
            ).fetchone()
        selected = self.get_image(str(row["value"])) if row else None
        if selected and selected.get("status") == "complete":
            return selected
        items = self.history(limit=1)
        return items[0] if items else None

    def select_image(self, image_id: str) -> bool:
        item = self.get_image(image_id)
        if not item or item.get("status") != "complete":
            return False
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO studio_state(key, value) VALUES('selected_image_id', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (image_id,),
            )
        return True

    def remember_reference(self, path: str, chat_id: int) -> dict:
        """Validate and privately copy a received image for later edits/references."""
        try:
            chat_id = int(chat_id)
        except (TypeError, ValueError):
            raise ImageStudioError("Telegram image reference has no valid chat ID.") from None
        if chat_id <= 0:
            raise ImageStudioError("Telegram image reference has no valid chat ID.")
        image = self._read_reference(str(path))
        reference_id = uuid.uuid4().hex
        self.references_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(image["name"]).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp"):
            suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[image["mime"]]
        destination = self.references_dir / f"{reference_id}{suffix}"
        temp_path = destination.with_suffix(destination.suffix + ".tmp")
        try:
            shutil.copyfile(image["path"], temp_path)
            os.replace(temp_path, destination)
        except OSError as exc:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                _LOG.exception("Could not remove partial Telegram reference image")
            raise ImageStudioError(
                f"Could not store the Telegram reference image ({type(exc).__name__})."
            ) from None

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connection() as conn:
                conn.execute(
                    "INSERT INTO image_references"
                    "(id, chat_id, source_name, file_path, description, created_at) "
                    "VALUES (?, ?, ?, ?, '', ?)",
                    (reference_id, chat_id, image["name"], str(destination), created_at),
                )
        except sqlite3.Error as exc:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                _LOG.exception("Could not remove unindexed Telegram reference image")
            raise ImageStudioError(
                f"Could not record the Telegram reference image ({type(exc).__name__})."
            ) from None
        return {
            "id": reference_id,
            "chat_id": chat_id,
            "source_name": image["name"],
            "file_path": str(destination),
            "description": "",
            "created_at": created_at,
        }

    def latest_reference(self, chat_id: int) -> dict | None:
        try:
            chat_id = int(chat_id)
        except (TypeError, ValueError):
            return None
        if chat_id <= 0:
            return None
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM image_references WHERE chat_id = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_reference_description(self, path: str, description: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE image_references SET description = ? WHERE file_path = ?",
                (str(description or "")[:12000], str(path)),
            )

    def status(self) -> dict:
        today = _utc_day()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT estimated_neurons FROM daily_usage WHERE utc_day = ?",
                (today,),
            ).fetchone()
        return {
            "model": MODEL_ID,
            "credentials_configured": bool(
                re.fullmatch(r"[0-9a-fA-F]{32}", os.environ.get("CF_ACCOUNT_ID", "").strip())
                and os.environ.get("CF_API_TOKEN", "").strip()
            ),
            "utc_day": today,
            "local_estimated_neurons": int(row["estimated_neurons"]) if row else 0,
            "local_safety_budget": LOCAL_DAILY_NEURON_BUDGET,
            "official_free_daily_neurons": FREE_DAILY_NEURONS,
            "account_balance_known": False,
        }

    def _reserve_local_budget(self, amount: int) -> int:
        day = _utc_day()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT estimated_neurons FROM daily_usage WHERE utc_day = ?",
                (day,),
            ).fetchone()
            used = int(row["estimated_neurons"]) if row else 0
            if used + amount > LOCAL_DAILY_NEURON_BUDGET:
                raise QuotaLimitError(
                    "JARVIS has reached its conservative local daily image-usage "
                    "budget. No request was sent. Cloudflare's account-wide balance "
                    "is not available to this app."
                )
            conn.execute(
                "INSERT INTO daily_usage(utc_day, estimated_neurons) VALUES(?, ?) "
                "ON CONFLICT(utc_day) DO UPDATE SET "
                "estimated_neurons = excluded.estimated_neurons",
                (day, used + amount),
            )
        return used + amount

    def cancel(self) -> bool:
        with self._lock:
            event = self._cancel_event
            if not self._active or event is None:
                return False
            event.set()
            return True

    def start_request(
        self,
        request: dict,
        on_event: Callable[[dict], None] | None = None,
    ) -> tuple[bool, str]:
        op = str((request or {}).get("operation") or "generate").strip().lower()
        if op == "cancel":
            cancelled = self.cancel()
            return (
                cancelled,
                "Cancellation requested. A request already sent to Cloudflare may still finish."
                if cancelled else "There is no image request to cancel.",
            )
        if op in ("history", "show_history"):
            self._emit(on_event, {"type": "history", "items": self.history()})
            return True, "Image history is ready."
        if op == "save":
            self._emit(on_event, {"type": "history", "items": self.history()})
            return True, "Generated images are already saved in the Image Studio library."
        if op not in ("generate", "edit", "variation", "reference"):
            return False, "Choose generate, edit, variation, reference, history, save, or cancel."

        with self._lock:
            if self._active:
                return False, "An image request is already in progress."
            cancel_event = threading.Event()
            self._active = True
            self._cancel_event = cancel_event
            worker = threading.Thread(
                target=self._run_request,
                args=(dict(request or {}), on_event, cancel_event),
                name="JarvisImageStudio",
                daemon=True,
            )
            try:
                worker.start()
            except Exception:
                self._active = False
                self._cancel_event = None
                raise
        return True, "Image request started."

    @staticmethod
    def _emit(callback: Callable[[dict], None] | None, event: dict) -> None:
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            _LOG.exception("Image Studio UI callback failed")

    def _progress(self, callback, status: str, message: str = "") -> None:
        self._emit(callback, {"type": "progress", "status": status, "message": message})

    def _run_request(self, request: dict, callback, cancel_event: threading.Event) -> None:
        record_id = uuid.uuid4().hex
        try:
            result = self._generate(request, record_id, callback, cancel_event)
            self._emit(callback, {"type": "complete", "image": result})
        except ImageStudioError as exc:
            self._mark_failed(record_id, str(exc))
            self._emit(callback, {"type": "failed", "message": str(exc)})
        except Exception as exc:
            _LOG.exception("Image Studio request failed")
            message = f"Image generation failed ({type(exc).__name__})."
            self._mark_failed(record_id, message)
            self._emit(callback, {"type": "failed", "message": message})
        finally:
            with self._lock:
                self._active = False
                self._cancel_event = None

    def _generate(self, request: dict, record_id: str, callback, cancel_event) -> dict:
        operation = str(request.get("operation") or "generate").strip().lower()
        width = self._dimension(request.get("width", 1024), "width")
        height = self._dimension(request.get("height", 1024), "height")
        try:
            guidance = float(request.get("guidance", 4.0))
        except (TypeError, ValueError):
            raise ImageStudioError("Guidance must be a number.") from None
        if not math.isfinite(guidance) or not 0 <= guidance <= 100:
            raise ImageStudioError("Guidance must be between 0 and 100.")
        seed_value = request.get("seed")
        seed = None if seed_value in (None, "") else self._integer(seed_value, "seed", 0, 2**31 - 1)

        provided_references = self._request_references(request)
        source = None
        if operation in ("edit", "variation"):
            source_id = str(request.get("image_id") or "").strip()
            source = self.get_image(source_id) if source_id else None
            if source is None and provided_references:
                source = {
                    "id": None,
                    "file_path": provided_references[0],
                    "original_prompt": "",
                }
            if source is None:
                source = self.selected_image()
            if not source or not source.get("file_path") or not Path(source["file_path"]).is_file():
                raise ImageStudioError(
                    "Select a saved image or add a reference image before editing."
                )

        original_prompt = _safe_prompt(request.get("prompt"), required=False)
        if operation == "variation" and not original_prompt:
            original_prompt = source["original_prompt"]
            if not original_prompt:
                raise ImageStudioError(
                    "Describe the variation you want to make to this reference image."
                )
            enhanced_prompt = (
                "Create a distinct variation of the reference image, preserving its "
                "main subject and key details. " + source["original_prompt"]
            )
        elif operation == "edit" and not original_prompt:
            raise ImageStudioError("Describe the change you want to make to the selected image.")
        elif operation == "edit":
            enhanced_prompt = (
                "Edit the reference image according to this request: "
                f"{original_prompt}. Preserve the original subject and details that the "
                "user did not ask to change."
            )
        elif not original_prompt and operation == "generate":
            raise ImageStudioError("Please describe the image you want to generate.")
        else:
            enhanced_prompt = original_prompt
        if operation == "reference" and not provided_references:
            raise ImageStudioError("Choose or share a reference image before generating from it.")
        enhanced_prompt = _safe_prompt(enhanced_prompt)

        reference_paths = provided_references
        if operation in ("edit", "variation"):
            source_path = str(source["file_path"])
            source_resolved = Path(source_path).resolve()
            reference_paths = [source_path] + [
                path for path in reference_paths if Path(path).resolve() != source_resolved
            ]
        if len(reference_paths) > MAX_REFERENCES:
            raise ImageStudioError(f"Select no more than {MAX_REFERENCES} reference images.")

        self._progress(callback, "understanding", "Preparing the image request.")
        reference_data = [self._read_reference(path) for path in reference_paths]
        reference_sizes = [entry["size"] for entry in reference_data]
        estimated = estimate_neurons(width, height, reference_sizes)

        if cancel_event.is_set():
            raise ImageStudioError("Image request cancelled before it was sent.")

        self._progress(callback, "quota", "Checking the local safety budget.")
        self._credentials()
        local_used = self._reserve_local_budget(estimated)
        self._insert_pending(
            record_id=record_id,
            original_prompt=original_prompt,
            enhanced_prompt=enhanced_prompt,
            operation=operation,
            references=reference_paths,
            parent_id=source.get("id") if source else None,
            width=width,
            height=height,
            seed=seed,
            estimated=estimated,
        )

        if cancel_event.is_set():
            raise ImageStudioError("Image request cancelled before it was sent.")

        self._progress(callback, "generating", "Sending one request to Cloudflare Workers AI.")
        image_bytes = self._call_cloudflare(
            prompt=enhanced_prompt,
            width=width,
            height=height,
            guidance=guidance,
            seed=seed,
            references=reference_data,
        )
        if cancel_event.is_set():
            raise ImageStudioError(
                "Cancellation arrived after the Cloudflare request was sent. "
                "The result was discarded; the provider may still have processed it."
            )

        self._progress(callback, "validating", "Validating the returned image.")
        image = self._validate_output(image_bytes)
        target_dir = self.edited_dir if operation == "edit" else self.generated_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        output_path = target_dir / f"{record_id}.png"
        temp_path = output_path.with_suffix(".png.tmp")
        thumbnail_path = self.thumbnail_dir / f"{record_id}.png"
        thumbnail_temp = thumbnail_path.with_suffix(".png.tmp")
        try:
            self.thumbnail_dir.mkdir(parents=True, exist_ok=True)
            image.save(temp_path, format="PNG", optimize=True)
            thumbnail = image.copy()
            thumbnail.thumbnail((320, 320), Image.Resampling.LANCZOS)
            thumbnail.save(thumbnail_temp, format="PNG", optimize=True)
            os.replace(temp_path, output_path)
            os.replace(thumbnail_temp, thumbnail_path)
        except Exception:
            for partial in (temp_path, thumbnail_temp, output_path, thumbnail_path):
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    _LOG.exception("Could not remove a partial Image Studio output")
            raise ImageStudioError("The generated image could not be saved to local storage.")

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connection() as conn:
                conn.execute(
                    "UPDATE images SET created_at = ?, file_path = ?, thumbnail_path = ?, "
                    "status = 'complete' WHERE id = ?",
                    (created_at, str(output_path), str(thumbnail_path), record_id),
                )
                conn.execute(
                    "INSERT INTO studio_state(key, value) VALUES('selected_image_id', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (record_id,),
                )
        except sqlite3.Error:
            for partial in (output_path, thumbnail_path):
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    _LOG.exception("Could not remove image files without history metadata")
            raise ImageStudioError("The image could not be recorded in Image Studio history.") from None

        self._progress(callback, "saving", "Saved the validated image to the local library.")
        self._progress(
            callback,
            "completed",
            f"Local estimate: {local_used:,} of {LOCAL_DAILY_NEURON_BUDGET:,} safety-budget Neurons used today (UTC).",
        )
        result = self.get_image(record_id)
        if result is None:
            raise ImageStudioError("The image was saved, but its history record could not be loaded.")
        return result

    @staticmethod
    def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
        try:
            result = int(value)
        except (TypeError, ValueError):
            raise ImageStudioError(f"{name.capitalize()} must be a whole number.") from None
        if not minimum <= result <= maximum:
            raise ImageStudioError(f"{name.capitalize()} must be between {minimum} and {maximum}.")
        return result

    @classmethod
    def _dimension(cls, value: object, name: str) -> int:
        return cls._integer(value, name, 256, 1920)

    @staticmethod
    def _request_references(request: dict) -> list[str]:
        raw = request.get("reference_paths", request.get("reference_path", []))
        if isinstance(raw, (str, os.PathLike)):
            raw = [raw] if str(raw).strip() else []
        if not isinstance(raw, (list, tuple)):
            raise ImageStudioError("Reference images must be local file paths.")
        paths = []
        for value in raw:
            path = str(value or "").strip()
            if path and path not in paths:
                paths.append(path)
        if len(paths) > MAX_REFERENCES:
            raise ImageStudioError(f"Select no more than {MAX_REFERENCES} reference images.")
        return paths

    @staticmethod
    def _read_reference(path_value: str) -> dict:
        path = Path(path_value).expanduser()
        try:
            if not path.is_file():
                raise ImageStudioError(f"Reference image not found: {path.name}")
            if path.stat().st_size > MAX_REFERENCE_BYTES:
                raise ImageStudioError(f"Reference image is larger than 20 MB: {path.name}")
            with Image.open(path) as image:
                width, height = image.size
                if (width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS
                        or width > 8192 or height > 8192):
                    raise ImageStudioError(f"Reference image dimensions are unsupported: {path.name}")
                image.verify()
            content = path.read_bytes()
        except ImageStudioError:
            raise
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ImageStudioError(f"Could not read reference image {path.name}: {type(exc).__name__}.") from None
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if mime_type not in ("image/png", "image/jpeg", "image/webp"):
            raise ImageStudioError(f"Use a PNG, JPEG, or WebP reference image: {path.name}")
        return {"path": str(path.resolve()), "name": path.name, "bytes": content,
                "mime": mime_type, "size": (width, height)}

    @staticmethod
    def _response_bytes(response: requests.Response) -> bytes:
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type.startswith("image/"):
            if len(response.content) > MAX_RESULT_BYTES:
                raise ProviderError("Cloudflare returned an image larger than the allowed size.")
            return response.content
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError):
            raise ProviderError("Cloudflare returned an unreadable image response.") from None
        result = payload.get("result", payload) if isinstance(payload, dict) else {}
        encoded = result.get("image") if isinstance(result, dict) else None
        if not isinstance(encoded, str) or not encoded.strip():
            raise ProviderError("Cloudflare's response did not contain a generated image.")
        encoded = encoded.strip()
        if encoded.startswith("data:") and "," in encoded:
            encoded = encoded.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (ValueError, base64.binascii.Error):
            raise ProviderError("Cloudflare returned an invalid image encoding.") from None
        if len(image_bytes) > MAX_RESULT_BYTES:
            raise ProviderError("Cloudflare returned an image larger than the allowed size.")
        return image_bytes

    @staticmethod
    def _provider_message(response: requests.Response) -> str:
        try:
            payload = response.json()
            errors = payload.get("errors", []) if isinstance(payload, dict) else []
            messages = [
                str(item.get("message", "")).strip()
                for item in errors if isinstance(item, dict) and item.get("message")
            ]
            if messages:
                return " ".join(messages)[:300]
        except (ValueError, json.JSONDecodeError):
            pass
        return ""

    def _call_cloudflare(self, prompt, width, height, guidance, seed, references) -> bytes:
        account_id, token = self._credentials()

        fields = [
            ("prompt", (None, prompt)),
            ("width", (None, str(width))),
            ("height", (None, str(height))),
            ("guidance", (None, str(guidance))),
        ]
        if seed is not None:
            fields.append(("seed", (None, str(seed))))
        for index, reference in enumerate(references):
            fields.append((
                f"input_image_{index}",
                (reference["name"], reference["bytes"], reference["mime"]),
            ))
        url = MODEL_URL.format(
            account_id=account_id,
            model=MODEL_ID,
        )
        try:
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                files=fields,
                timeout=(15, 180),
            )
        except requests.Timeout:
            raise ProviderError(
                "Cloudflare request timed out. It was not retried because the provider "
                "may already have processed it; check the image history before trying again."
            ) from None
        except requests.RequestException as exc:
            raise ProviderError(
                f"Could not reach Cloudflare ({type(exc).__name__}). The request was not retried."
            ) from None

        if not response.ok:
            detail = self._provider_message(response)
            lower = detail.lower()
            if response.status_code in (401, 403):
                message = "Cloudflare rejected the credentials or the token lacks Workers AI permission."
            elif response.status_code == 429 or any(
                term in lower for term in ("quota", "daily limit", "neurons", "billing")
            ):
                message = (
                    "Cloudflare rejected the request due to a quota or rate limit. "
                    "No fallback model was used."
                )
            elif response.status_code == 404:
                message = "Cloudflare could not find this model for the account."
            else:
                message = f"Cloudflare returned HTTP {response.status_code}."
            if detail:
                message += f" {detail}"
            raise ProviderError(message)
        return self._response_bytes(response)

    @staticmethod
    def _credentials() -> tuple[str, str]:
        account_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
        token = os.environ.get("CF_API_TOKEN", "").strip()
        if not account_id or not token:
            raise ProviderError(
                "Set CF_ACCOUNT_ID and CF_API_TOKEN in the Windows environment, then restart JARVIS."
            )
        if not re.fullmatch(r"[0-9a-fA-F]{32}", account_id):
            raise ProviderError("CF_ACCOUNT_ID must be the 32-character Cloudflare account ID.")
        return account_id, token

    @staticmethod
    def _validate_output(image_bytes: bytes) -> Image.Image:
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ImageStudioError("The returned image has unsupported dimensions.")
                image.verify()
            with Image.open(io.BytesIO(image_bytes)) as image:
                return image.convert("RGBA" if "A" in image.getbands() else "RGB")
        except ImageStudioError:
            raise
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ImageStudioError(f"Cloudflare's result was not a valid image ({type(exc).__name__}).") from None

    def _insert_pending(
        self, record_id, original_prompt, enhanced_prompt, operation, references,
        parent_id, width, height, seed, estimated,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO images(
                    id, original_prompt, enhanced_prompt, model, created_at, image_type,
                    file_path, thumbnail_path, reference_paths, parent_id, status, error, width, height,
                    seed, estimated_neurons
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, 'pending', NULL, ?, ?, ?, ?)""",
                (
                    record_id, original_prompt, enhanced_prompt, MODEL_ID, created_at,
                    operation, json.dumps(references), parent_id, width, height, seed, estimated,
                ),
            )

    def _mark_failed(self, record_id: str, message: str) -> None:
        try:
            with self._connection() as conn:
                conn.execute(
                    "UPDATE images SET status = 'failed', error = ? WHERE id = ?",
                    (message[:500], record_id),
                )
        except sqlite3.Error:
            _LOG.exception("Could not save Image Studio failure status")


_MANAGER: ImageStudioManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_manager() -> ImageStudioManager:
    global _MANAGER
    if _MANAGER is None:
        with _MANAGER_LOCK:
            if _MANAGER is None:
                _MANAGER = ImageStudioManager()
    return _MANAGER
