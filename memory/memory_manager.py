import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
import uuid
from datetime import datetime, timezone
from threading import RLock
from pathlib import Path
import sys


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


BASE_DIR         = get_base_dir()
MEMORY_PATH      = BASE_DIR / "memory" / "long_term.json"
_lock            = RLock()
MAX_VALUE_LENGTH = 1_600
CATEGORIES = (
    "identity", "preferences", "instructions", "projects", "goals",
    "relationships", "technical_knowledge", "workflows", "decisions",
    "events", "wishes", "notes",
)
_ENTRY_FIELDS = {
    "importance", "confidence", "reason", "project", "related", "source",
    "source_ref", "review_after", "explicit_user_request",
}
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(?:api[_ -]?key|password|passphrase|secret|access[_ -]?token|"
               r"refresh[_ -]?token|private[_ -]?key|bearer)\s*[:=]\s*\S{6,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|"
               r"xox[baprs]-[A-Za-z0-9-]{15,})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"),
)
_SENSITIVE_TERMS = re.compile(
    r"(?i)\b(?:diagnos(?:is|ed)|medical condition|health condition|"
    r"diabet(?:es|ic)|cancer|asthma|mental illness|depression|anxiety|"
    r"bank account|credit card|social security number|passport number|"
    r"religion|religious belief|race|ethnicity|sexual orientation|"
    r"political affiliation|income|debt|home address|exact address)\b"
)
_MEMORY_CONSENT_DIRECTIVE = re.compile(
    r"(?i)(?:^\s*(?:please\s+)?(?:remember|save|store|memorize|keep\s+in\s+mind)\b|"
    r"\b(?:please|can you|could you|would you|i want you to|i would like you to|"
    r"i'd like you to|i request you to)\s+"
    r"(?:please\s+)?(?:remember|save|store|memorize)\b|"
    r"\b(?:hey\s+)?jarvis[, ]+\s*(?:remember|save|store|memorize)\b|"
    r"\b(?:hatırla|hatırlayın|aklında tut|aklınızda tut|kaydet|recuerda|guarda|"
    r"souviens-toi|mémorise|memorise|merk dir|speichere|"
    r"याद\s+रखो|याद\s+रखना|याद\s+रखिए|सहेजें|"
    r"запомни|помни|сохрани|记住|请记住|保存|覚えて|記憶して)\b)"
)
_MEMORY_CONSENT_NEGATION = re.compile(
    r"(?i)\b(?:don't|do not|never|not to|stop|i do not want you to|i don't want you to)\s+"
    r"(?:ever\s+)?(?:remember|save|store|memorize|keep|hatırla|kaydet)\b|"
    r"\bno\s+(?:recuerdes|guardes)\b|"
    r"\bne\s+(?:te\s+)?(?:souviens|mémorise|memorise)\b.*\bpas\b|"
    r"\bне\s+(?:запоминай|сохраняй|помни)\b|"
    r"(?:不要|别|不必)(?:记住|保存)|(?:覚えないで|記憶しないで)"
)
_CONSENT_STOP_WORDS = {
    "about", "after", "also", "and", "are", "been", "being", "condition",
    "could", "diagnosed", "diagnosis", "details", "fact", "from", "have",
    "health", "here", "information", "into", "is", "keep", "known",
    "memory", "medical", "me", "my", "note", "number", "person", "please",
    "preference", "remember", "save", "status", "store", "that", "the",
    "their", "them", "there", "this", "user", "was", "with", "you",
}


class MemoryStoreError(RuntimeError):
    """A memory write could not be completed without risking existing data."""


class MemoryRejectedError(ValueError):
    """A memory fact failed a privacy or quality guard."""


def has_explicit_memory_consent(user_text: str, key: str, value: str) -> bool:
    """Verify consent from the actual user message, not model tool arguments."""
    text = unicodedata.normalize("NFKC", str(user_text or "")).casefold()
    directive = _MEMORY_CONSENT_DIRECTIVE.search(text)
    if not directive or _MEMORY_CONSENT_NEGATION.search(text):
        return False

    terms = [
        token.casefold()
        for token in re.findall(r"[^\W_]+", str(value or ""), flags=re.UNICODE)
        if token.casefold() not in _CONSENT_STOP_WORDS
        and (len(token) >= 4 or (token.isdigit() and len(token) >= 2))
    ]
    if not terms:
        return False
    boundary = re.compile(r"[.!?;。\n]")
    start = max(
        (match.end() for match in boundary.finditer(text, 0, directive.start())),
        default=0,
    )
    end_match = boundary.search(text, directive.end())
    end = end_match.start() if end_match else len(text)
    sentence = text[start:end]

    def contains_fact_term(segment: str) -> bool:
        message_terms = re.findall(r"[^\W_]+", segment, flags=re.UNICODE)
        return any(
            word == term or (len(term) >= 6 and word.startswith(term[:5]))
            for term in terms
            for word in message_terms
        )

    if contains_fact_term(sentence):
        return True
    if re.search(r"(?i)\b(?:this|that|it|bunu|şunu)\b", sentence):
        previous_start = max(
            (match.end() for match in boundary.finditer(text, 0, start)),
            default=0,
        )
        return contains_fact_term(text[previous_start:start])
    return False


# ── Why there are two very different numbers here ────────────────────────────
#
# There used to be one: MEMORY_MAX_CHARS = 2200, applied to the whole store. It
# was a *storage* limit, and it existed only because the entire memory was
# pasted into the system prompt on every connect — so growing the memory grew
# every single request. When it filled, _trim_to_limit() deleted the oldest
# entries and printed one line to a console nobody reads. A memory described as
# "deeply remembers projects, preferences and personal context" was in practice
# two pages long, and quietly forgot your sister's name after a few weeks.
#
# Storage and prompt budget are now separate concerns:
#
#   MEMORY_MAX_CHARS  — a runaway guard, not a feature limit. Nothing normal
#                       reaches it; a bug writing in a loop does.
#   PROMPT_CORE_CHARS — what actually rides in the system prompt every session.
#                       Smaller than the old whole-memory dump, so sessions
#                       start *faster* than before, not slower.
#
# Everything above the core stays on disk and is fetched on demand by the
# recall_memory tool — see search_memory() and format_memory_for_prompt().
MEMORY_MAX_CHARS  = 200_000
PROMPT_CORE_CHARS = 900
PROMPT_INDEX_CHARS = 420
# Most entries any one category may contribute to the core block, so a person
# with forty stored preferences still gets their sister into the prompt.
PROMPT_MAX_PER_CATEGORY = 6

def _empty_memory() -> dict:
    return {
        **{category: {} for category in CATEGORIES},
        "sessions": [],
        "tombstones": [],
        "archive": [],
    }


def _read_memory_unlocked() -> dict:
    if not MEMORY_PATH.exists():
        return _empty_memory()
    try:
        data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"[Memory] Load error; existing file will be preserved until it is backed up: {exc}")
        return _empty_memory()
    if not isinstance(data, dict):
        print("[Memory] Load error; root value is not an object and will be preserved.")
        return _empty_memory()

    recovery = data.get("_recovery")
    if not isinstance(recovery, dict):
        recovery = {}
        data["_recovery"] = recovery
    for key in CATEGORIES:
        if key not in data:
            data[key] = {}
        elif not isinstance(data[key], dict):
            recovery[key] = data[key]
            data[key] = {}
    if "sessions" not in data:
        data["sessions"] = []
    elif not isinstance(data["sessions"], list):
        recovery["sessions"] = data["sessions"]
        data["sessions"] = []
    if "tombstones" not in data:
        data["tombstones"] = []
    elif not isinstance(data["tombstones"], list):
        recovery["tombstones"] = data["tombstones"]
        data["tombstones"] = []
    if "archive" not in data:
        data["archive"] = []
    elif not isinstance(data["archive"], list):
        recovery["archive"] = data["archive"]
        data["archive"] = []
    return data

def load_memory() -> dict:
    with _lock:
        return _read_memory_unlocked()

def _all_entries(memory: dict) -> list[tuple]:
    entries = []
    for cat, items in memory.items():
        if not isinstance(items, dict):
            continue
        for key, entry in items.items():
            if isinstance(entry, dict) and "value" in entry:
                entries.append((cat, key, entry))
    return entries


# Registered by the app so a size-limit refusal reaches the activity log.
_trim_notifier = None


def set_trim_notifier(fn) -> None:
    """Register a callable(str) that surfaces memory-capacity refusals."""
    global _trim_notifier
    _trim_notifier = fn


def _trim_to_limit(memory: dict) -> dict:
    if len(json.dumps(memory, ensure_ascii=False)) <= MEMORY_MAX_CHARS:
        return memory
    if _trim_notifier is not None:
        _trim_notifier(
            "Memory storage is at its size limit; no existing memories were removed."
        )
    raise MemoryStoreError(
        "Memory storage is at its size limit; no existing memories were removed. "
        "Review or archive entries before saving more."
    )


def _backup_invalid_store_unlocked() -> None:
    if not MEMORY_PATH.exists():
        return
    try:
        current = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        current = None
    if isinstance(current, dict):
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup = MEMORY_PATH.with_name(f"{MEMORY_PATH.stem}.corrupt-{stamp}.bak")
    try:
        shutil.copy2(MEMORY_PATH, backup)
    except OSError as exc:
        raise MemoryStoreError(
            f"Could not back up the unreadable memory file; it was not overwritten: {exc}"
        ) from exc
    print(f"[Memory] Preserved unreadable memory file at {backup.name}")


def _write_memory_unlocked(memory: dict) -> None:
    memory = _trim_to_limit(memory)
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _backup_invalid_store_unlocked()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=MEMORY_PATH.parent,
            prefix=f".{MEMORY_PATH.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(memory, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, MEMORY_PATH)
    except OSError as exc:
        raise MemoryStoreError(f"Could not safely write memory: {exc}") from exc
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError as exc:
                print(f"[Memory] Could not remove temporary file {temp_path.name}: {exc}")

def save_memory(memory: dict) -> None:
    if not isinstance(memory, dict):
        raise TypeError("memory must be an object")
    with _lock:
        _write_memory_unlocked(memory)


def update_auxiliary_memory(key: str, value) -> None:
    if not isinstance(key, str) or not key or key.startswith("_"):
        raise ValueError("an auxiliary memory key is required")
    with _lock:
        memory = _read_memory_unlocked()
        memory[key] = value
        _write_memory_unlocked(memory)


def _truncate_value(val: str) -> str:
    if isinstance(val, str) and len(val) > MAX_VALUE_LENGTH:
        return val[:MAX_VALUE_LENGTH].rstrip() + "…"
    return val


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _score_value(value, default: float) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return default


def _normalise_related(value) -> list[str]:
    if isinstance(value, str):
        values = re.split(r"[,;\n]+", value)
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = []
    seen, related = set(), []
    for item in values:
        text = str(item or "").strip()[:100]
        marker = text.casefold()
        if text and marker not in seen:
            related.append(text)
            seen.add(marker)
        if len(related) >= 12:
            break
    return related


def _validate_memory_fact(category: str, key: str, payload: dict) -> None:
    value = str(payload.get("value") or "").strip()
    if category not in CATEGORIES:
        raise MemoryRejectedError("Choose a supported memory category.")
    if not key.strip() or not value:
        raise MemoryRejectedError("A memory key and value are both required.")

    secret_name = re.search(
        r"(?i)(?<![a-z0-9])(?:password|passphrase|api[_ -]?key|access[_ -]?token|"
        r"refresh[_ -]?token|private[_ -]?key|credential|secret)(?![a-z0-9])",
        key,
    )
    related = payload.get("related", [])
    if not isinstance(related, (str, list, tuple, set)):
        related = []
    combined = "\n".join(
        [key, value, str(payload.get("project") or ""),
         str(payload.get("reason") or ""), str(payload.get("source") or ""),
         " ".join(str(item) for item in related) if not isinstance(related, str) else related]
    )
    if secret_name or any(pattern.search(combined) for pattern in _SECRET_PATTERNS):
        raise MemoryRejectedError(
            "This looks like a password, API key, token, or other credential; "
            "credentials are never stored in memory."
        )

    sensitive_key = re.search(
        r"(?i)(?<![a-z0-9])(?:health|medical|diagnosis|bank|credit|religion|"
        r"race|ethnicity|sexuality|sexual[_ -]?orientation|politics|political|"
        r"income|debt|address|passport|social_security)(?![a-z0-9])",
        key,
    )
    has_consent = has_explicit_memory_consent(
        payload.get("_user_text", ""), key, value
    )
    if (sensitive_key or _SENSITIVE_TERMS.search(combined)) and not has_consent:
        raise MemoryRejectedError(
            "This may be sensitive personal information; it is only stored when "
            "the user explicitly asks JARVIS to remember it."
        )


def _memory_entry(existing, payload: dict, new_value: str, key: str) -> dict:
    payload = dict(payload)
    payload["explicit_user_request"] = has_explicit_memory_consent(
        payload.get("_user_text", ""), key, new_value
    )
    now = _now()
    stamp = now.isoformat(timespec="seconds")
    day = now.date().isoformat()
    old_value = _entry_value(existing)
    old = dict(existing) if isinstance(existing, dict) else {}

    if old_value == new_value and old:
        entry = dict(old)
        changed = False
        defaults = {
            "id": uuid.uuid4().hex,
            "created_at": old.get("updated_at") or old.get("updated") or stamp,
            "updated_at": old.get("updated_at") or old.get("updated") or stamp,
            "importance": 0.65,
            "confidence": 0.65,
            "source": "legacy",
            "project": "",
            "related": [],
            "history": [],
        }
        for field, default in defaults.items():
            if field not in entry:
                entry[field] = default
                changed = True
        for field in _ENTRY_FIELDS:
            if field in payload and payload[field] is not None:
                new_field = payload[field]
                if field in ("importance", "confidence"):
                    new_field = _score_value(new_field, float(old.get(field, 0.65)))
                elif field == "related":
                    new_field = _normalise_related(new_field)
                elif isinstance(new_field, str):
                    new_field = new_field.strip()
                if entry.get(field) != new_field:
                    entry[field] = new_field
                    changed = True
        if payload.get("explicit_user_request") is True:
            entry["explicit_user_request"] = True
            entry["consent_at"] = stamp
            entry["consent_verified_by"] = "user_message"
            changed = True
        if changed:
            entry["updated_at"] = stamp
        return entry

    history = old.get("history", [])
    history = list(history) if isinstance(history, list) else []
    if old_value:
        previous = {
            "value": old_value,
            "updated": old.get("updated", ""),
            "updated_at": old.get("updated_at", ""),
            "importance": old.get("importance", 0.65),
            "confidence": old.get("confidence", 0.65),
            "project": old.get("project", ""),
        }
        history.append(previous)

    entry = {
        "id": old.get("id") or uuid.uuid4().hex,
        "value": new_value,
        "created_at": old.get("created_at") or stamp,
        "updated_at": stamp,
        "updated": day,
        "importance": _score_value(
            payload.get("importance")
            if payload.get("importance") is not None else old.get("importance"),
            0.65,
        ),
        "confidence": _score_value(
            payload.get("confidence")
            if payload.get("confidence") is not None else old.get("confidence"),
            0.75,
        ),
        "source": str(payload.get("source") or old.get("source") or "conversation"),
        "reason": str(
            payload.get("reason")
            if payload.get("reason") is not None else old.get("reason", "")
        ).strip()[:300],
        "project": str(
            payload.get("project")
            if payload.get("project") is not None else old.get("project", "")
        ).strip()[:120],
        "related": _normalise_related(
            payload.get("related")
            if payload.get("related") is not None else old.get("related", [])
        ),
        "history": history[-8:],
    }
    for field in ("source_ref", "review_after"):
        value = payload.get(field, old.get(field))
        if value:
            entry[field] = str(value).strip()[:160]
    if payload.get("explicit_user_request") is True:
        entry["explicit_user_request"] = True
        entry["consent_at"] = stamp
        entry["consent_verified_by"] = "user_message"
    return entry


def _recursive_update(target: dict, updates: dict) -> bool:
    changed = False
    for key, value in updates.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, dict) and "value" not in value:
            if key not in target or not isinstance(target[key], dict):
                target[key] = {}
                changed = True
            if _recursive_update(target[key], value):
                changed = True
        else:
            existing = target.get(key, {})
            payload = value if isinstance(value, dict) else {"value": value}
            new_val = _truncate_value(str(payload["value"]))
            entry = _memory_entry(existing, payload, new_val, str(key))
            if entry != existing:
                target[key] = entry
                changed = True
    return changed


def update_memory(memory_update: dict) -> dict:
    if not isinstance(memory_update, dict) or not memory_update:
        return load_memory()
    with _lock:
        memory = _read_memory_unlocked()
        tombstones = memory.get("tombstones", [])
        remove_fingerprints = set()
        for category, items in memory_update.items():
            if category not in CATEGORIES or not isinstance(items, dict):
                continue
            for key, value in items.items():
                payload = value if isinstance(value, dict) else {"value": value}
                if "value" in payload:
                    _validate_memory_fact(str(category), str(key), payload)
                    fingerprint = _memory_fingerprint(
                        str(category), str(key),
                        _truncate_value(str(payload.get("value") or "").strip()),
                    )
                    match = any(
                        isinstance(item, dict) and item.get("fingerprint") == fingerprint
                        for item in tombstones
                    ) if isinstance(tombstones, list) else False
                    has_consent = has_explicit_memory_consent(
                        payload.get("_user_text", ""), str(key),
                        str(payload.get("value") or ""),
                    )
                    if match and not has_consent:
                        raise MemoryRejectedError(
                            "This memory was previously forgotten. Only store it again "
                            "if the user explicitly asks JARVIS to remember it."
                        )
                    if match:
                        remove_fingerprints.add(fingerprint)
        if remove_fingerprints and isinstance(tombstones, list):
            memory["tombstones"] = [
                item for item in tombstones
                if not (isinstance(item, dict)
                        and item.get("fingerprint") in remove_fingerprints)
            ]
        if _recursive_update(memory, memory_update):
            _write_memory_unlocked(memory)
            print(f"[Memory] Saved: {list(memory_update.keys())}")
        return memory

def _entry_value(entry) -> str:
    """Accept both the {'value': ..., 'updated': ...} shape and a bare string,
    because early versions of the store wrote plain strings."""
    if isinstance(entry, dict):
        return str(entry.get("value", "") or "").strip()
    return str(entry or "").strip()


def _pretty(key: str) -> str:
    return key.replace("_", " ").strip()


# Identity is always in the prompt; these categories compete for the remaining
# budget by importance, confidence, and recency.
_CATEGORY_LABELS = {
    "preferences":        "Preferences",
    "instructions":       "Standing instructions",
    "projects":           "Projects",
    "goals":              "Goals",
    "relationships":      "People and relationships",
    "technical_knowledge":"Technical knowledge",
    "workflows":          "Workflows",
    "decisions":          "Important decisions",
    "events":             "Important events",
    "wishes":             "Wishes and plans",
    "notes":              "Notes",
}

_IDENTITY_FIELDS = ["name", "age", "birthday", "city", "job",
                    "language", "school", "nationality"]


def format_memory_for_prompt(memory: dict | None) -> str:
    """Build the memory block that goes into the system prompt.

    This used to dump everything. It now sends three things:

      1. IDENTITY  - always, in full. It is small, and it is wrong for the
         assistant to have to look up your name.
      2. RELEVANT  - a bounded mix of important, confident, and recent entries
         from the other categories.
      3. AN INDEX  - the *keys* of everything else, values omitted.

    Point 3 is what makes recall work at all. A model cannot decide to look
    something up if it does not know the thing exists: with only points 1 and 2,
    "who is Ayse?" would get "I don't know" while ayse_sister sat on disk
    unread. The index costs a few hundred characters and turns recall from a
    gamble into a lookup.

    Net effect on latency: this block is SMALLER than the old full dump, so
    every session connects with fewer tokens. Occasionally the model spends one
    extra round trip on recall_memory - covered by the acknowledgment it
    already speaks before any slow step."""
    if not memory:
        return ""

    core_lines: list[str] = []

    # 1. Identity - always, in full
    identity = memory.get("identity", {}) or {}
    for field in _IDENTITY_FIELDS:
        val = _entry_value(identity.get(field))
        if not val:
            continue
        if field == "language":
            # Labelled as an observation, not a setting. A bare "Language:
            # English" line written months ago reads like a standing order and
            # was one of the reasons a Turkish question came back in English.
            core_lines.append(
                f"Has spoken to you in: {val} (an observation about the past — "
                f"always answer in the language of their CURRENT message)")
        else:
            core_lines.append(f"{field.title()}: {val}")
    for key, entry in identity.items():
        if key in _IDENTITY_FIELDS:
            continue
        val = _entry_value(entry)
        if val:
            core_lines.append(f"{_pretty(key).title()}: {val}")

    # 2. A small mix of high-value and recent memories, never the whole store.
    rest: list[tuple[float, str, str, str, str]] = []
    for cat in _CATEGORY_LABELS:
        items = memory.get(cat, {})
        if not isinstance(items, dict):
            continue
        for key, entry in items.items():
            val = _entry_value(entry)
            if not val:
                continue
            updated = (entry.get("updated", "") if isinstance(entry, dict) else "") or "0000-00-00"
            importance = _score_value(
                entry.get("importance", 0.65) if isinstance(entry, dict) else 0.65,
                0.65,
            )
            confidence = _score_value(
                entry.get("confidence", 0.65) if isinstance(entry, dict) else 0.65,
                0.65,
            )
            rank = importance * 2 + confidence + (0.25 if updated >= datetime.now().date().isoformat() else 0)
            rest.append((rank, updated, cat, key, val))
    rest.sort(key=lambda t: (t[0], t[1]), reverse=True)

    used    = sum(len(l) + 1 for l in core_lines)
    shown: dict[str, list[str]] = {}
    overflow: dict[str, list[str]] = {}

    # Rank decides order, but no single category may take the whole budget.
    # Without the cap, someone with forty stored preferences gets a prompt that
    # is forty preferences and not one person's name — the categories that
    # matter most in conversation are also the ones that change least often, so
    # pure recency systematically buries them.
    per_cat_used: dict[str, int] = {}
    for _rank, _updated, cat, key, val in rest:
        entry = memory[cat][key]
        confidence = _score_value(
            entry.get("confidence", 0.65) if isinstance(entry, dict) else 0.65,
            0.65,
        )
        project = str(entry.get("project") or "").strip() if isinstance(entry, dict) else ""
        uncertainty = " (tentative)" if confidence < 0.55 else ""
        scope = f" [{project}]" if project else ""
        line = f"  - {_pretty(key).title()}{scope}{uncertainty}: {val}"
        if (per_cat_used.get(cat, 0) < PROMPT_MAX_PER_CATEGORY
                and used + len(line) + 1 <= PROMPT_CORE_CHARS):
            shown.setdefault(cat, []).append(line)
            per_cat_used[cat] = per_cat_used.get(cat, 0) + 1
            used += len(line) + 1
        else:
            overflow.setdefault(cat, []).append(_pretty(key))

    # The index is a table of contents, so it is interleaved across categories
    # rather than continuing in recency order. Sorted by recency it would list
    # twenty-four preferences before the first relationship, and the one entry
    # the index exists for — the old fact the model has no other way to know
    # about — would fall off the end.
    indexed: list[str] = []
    if overflow:
        cats  = [c for c in _CATEGORY_LABELS if overflow.get(c)]
        cursor = {c: 0 for c in cats}
        while cats:
            for cat in list(cats):
                i = cursor[cat]
                if i >= len(overflow[cat]):
                    cats.remove(cat)
                    continue
                indexed.append(overflow[cat][i])
                cursor[cat] = i + 1

    for cat, label in _CATEGORY_LABELS.items():
        if shown.get(cat):
            core_lines.append("")
            core_lines.append(f"{label}:")
            core_lines.extend(shown[cat])

    if not core_lines and not indexed:
        return ""

    out = [
        "[WHAT YOU KNOW ABOUT THIS PERSON — use naturally, never recite like a list]",
        *core_lines,
    ]

    # 3. The index of what is on disk but not in this prompt
    if indexed:
        budget, names = PROMPT_INDEX_CHARS, []
        for n in indexed:
            if budget - len(n) - 2 < 0:
                break
            names.append(n)
            budget -= len(n) + 2
        if names:
            out.append("")
            out.append(
                "[ALSO REMEMBERED — values not shown here. Call recall_memory "
                "with a keyword to read any of these before saying you do not know]"
            )
            out.append(", ".join(names)
                       + (f" (+{len(indexed) - len(names)} more)"
                          if len(indexed) > len(names) else ""))

    return "\n".join(out) + "\n"


# ── Recall ────────────────────────────────────────────────────────────────────

def _score(query_words: list[str], cat: str, key: str, value: str) -> int:
    """Cheap lexical relevance. No embeddings, no network, no model call - this
    runs in well under a millisecond, which is the entire point: recall must
    cost one model round trip, never two."""
    hay_key = _pretty(key).lower()
    hay_val = value.lower()
    score   = 0
    for w in query_words:
        if not w:
            continue
        if w == hay_key:
            score += 10
        elif w in hay_key:
            score += 6
        if w in hay_val:
            score += 3
        if w in cat:
            score += 1
    return score


def search_memory(query: str, limit: int = 8) -> str:
    """Find stored facts matching `query`. Backs the recall_memory tool.

    An empty query is treated as "show me everything you know", capped - the
    model asks that when the user says "what do you remember about me?"."""
    memory = load_memory()
    words  = [w for w in re.split(r"[^\w]+", (query or "").lower()) if len(w) > 1]

    rows: list[tuple[float, str, str, str, str, float]] = []
    for cat in CATEGORIES:
        items = memory.get(cat, {})
        if not isinstance(items, dict):
            continue
        for key, entry in items.items():
            val = _entry_value(entry)
            if not val:
                continue
            s = _score(words, cat, key, val) if words else 1
            if isinstance(entry, dict):
                project = str(entry.get("project") or "")
                related = " ".join(_normalise_related(entry.get("related", [])))
                if words:
                    s += _score(words, cat, project, related)
                importance = _score_value(entry.get("importance", 0.65), 0.65)
                confidence = _score_value(entry.get("confidence", 0.65), 0.65)
                updated = str(entry.get("updated") or "")
            else:
                project, importance, confidence, updated = "", 0.65, 0.65, ""
            if s > 0:
                rank = s + importance * 2 + confidence + (
                    0.25 if updated >= datetime.now().date().isoformat() else 0
                )
                rows.append((rank, cat, key, val, project, confidence))

    if not rows:
        return (f"Nothing stored about '{query}'." if query
                else "I have not stored anything about this person yet.")

    rows.sort(key=lambda row: (-row[0], row[2]))
    lines = []
    for _rank, cat, key, val, project, confidence in rows[:max(1, limit)]:
        project_label = f" [{project}]" if project else ""
        uncertainty = " (tentative)" if confidence < 0.55 else ""
        lines.append(f"{cat}/{_pretty(key)}{project_label}{uncertainty}: {val}")
    head  = (f"Stored facts matching '{query}':" if query
             else "Everything currently stored:")
    more  = (f"\n(+{len(rows) - len(lines)} more — search with a narrower keyword)"
             if len(rows) > len(lines) else "")
    return head + "\n" + "\n".join(lines) + more


def all_entries_for_ui() -> list[dict]:
    """Flat list for the memory panel: what JARVIS knows, and when it learned it.
    Sorted newest first so the panel opens on what changed most recently."""
    memory = load_memory()
    rows = []
    for cat, items in memory.items():
        if not isinstance(items, dict):
            continue
        for key, entry in items.items():
            val = _entry_value(entry)
            if not val:
                continue
            rows.append({
                "category": cat,
                "key":      key,
                "value":    val,
                "updated":  (entry.get("updated", "") if isinstance(entry, dict) else ""),
                "id":       (entry.get("id", "") if isinstance(entry, dict) else ""),
                "importance": _score_value(entry.get("importance", 0.65), 0.65)
                    if isinstance(entry, dict) else 0.65,
                "confidence": _score_value(entry.get("confidence", 0.65), 0.65)
                    if isinstance(entry, dict) else 0.65,
                "project":  (entry.get("project", "") if isinstance(entry, dict) else ""),
                "related":  (entry.get("related", []) if isinstance(entry, dict) else []),
                "history_count": len(entry.get("history", []))
                    if isinstance(entry, dict) and isinstance(entry.get("history"), list) else 0,
            })
    rows.sort(key=lambda r: (r["updated"] or "0000-00-00"), reverse=True)
    return rows

def remember(
    key: str,
    value: str,
    category: str = "notes",
    importance: float | None = None,
    confidence: float | None = None,
    project: str | None = None,
    related: list[str] | None = None,
    source: str = "conversation",
    reason: str | None = None,
    user_text: str = "",
) -> str:
    key = str(key or "").strip()
    value = str(value or "").strip()
    category = str(category or "notes")
    category = category if category in CATEGORIES else "notes"
    has_consent = has_explicit_memory_consent(user_text, key, value)
    payload = {
        "value": value,
        "importance": importance,
        "confidence": confidence,
        "project": project,
        "related": related,
        "source": source,
        "reason": reason,
        "explicit_user_request": has_consent,
        "_user_text": user_text,
    }
    _validate_memory_fact(category, key, payload)
    value = _truncate_value(value)
    payload["value"] = value

    with _lock:
        memory = _read_memory_unlocked()
        tombstones = memory.get("tombstones", [])
        fingerprint = _memory_fingerprint(category, key, value)
        matching = [
            item for item in tombstones
            if isinstance(item, dict) and item.get("fingerprint") == fingerprint
        ] if isinstance(tombstones, list) else []
        if matching and not has_consent:
            raise MemoryRejectedError(
                "This memory was previously forgotten. Only store it again if the "
                "user explicitly asks JARVIS to remember it."
            )
        if matching:
            memory["tombstones"] = [
                item for item in tombstones
                if not (isinstance(item, dict) and item.get("fingerprint") == fingerprint)
            ]
        changed = _recursive_update(memory.setdefault(category, {}), {key: payload})
        if changed or matching:
            _write_memory_unlocked(memory)
    return f"Remembered: {category}/{key}."


def _memory_fingerprint(category: str, key: str, value: str) -> str:
    normalized = " ".join(str(value or "").casefold().split())
    return hashlib.sha256(
        f"{category.casefold()}|{key.casefold()}|{normalized}".encode("utf-8")
    ).hexdigest()


def forget(key: str, category: str | None = None) -> str:
    key = str(key or "").strip()
    if not key:
        return "No memory query was provided; nothing was changed."
    with _lock:
        memory = _read_memory_unlocked()
        if category is not None and category not in CATEGORIES:
            return f"Not found: {category}/{key}"
        exact = []
        partial = []
        query = key.casefold()
        candidate_categories = (category,) if category is not None else CATEGORIES
        for candidate_category in candidate_categories:
            items = memory.get(candidate_category, {})
            if not isinstance(items, dict):
                continue
            for candidate_key, entry in items.items():
                value = _entry_value(entry)
                if candidate_key.casefold() == query or value.casefold() == query:
                    exact.append((candidate_category, candidate_key))
                elif query in candidate_key.casefold() or query in value.casefold():
                    partial.append((candidate_category, candidate_key))
        if category is None or key not in memory.get(category, {}):
            matches = exact or partial
            if len(matches) > 1:
                return "More than one memory matches: " + ", ".join(
                    f"{cat}/{match_key}" for cat, match_key in matches[:8]
                ) + ". Nothing was changed; narrow the request."
            if not matches:
                return f"Not found: {key}"
            category, key = matches[0]
        cat = memory.get(category, {})
        if not isinstance(cat, dict) or key not in cat:
            return f"Not found: {category}/{key}"
        value = _entry_value(cat[key])
        del cat[key]
        if value:
            tombstones = memory.setdefault("tombstones", [])
            tombstones.append({
                "fingerprint": _memory_fingerprint(category, key, value),
                "category": category,
                "key": key,
                "forgotten_at": _now().isoformat(timespec="seconds"),
            })
            memory["tombstones"] = tombstones[-500:]
        _write_memory_unlocked(memory)
        return f"Forgotten: {category}/{key}"


forget_memory = forget


def consolidate_memory(category: str, keep_key: str, archive_keys: list[str]) -> str:
    if category not in CATEGORIES:
        raise MemoryRejectedError("Choose a supported memory category.")
    keep_key = str(keep_key or "").strip()
    if isinstance(archive_keys, str):
        archive_keys = [archive_keys]
    keys = list(dict.fromkeys(str(key or "").strip() for key in archive_keys or []))
    keys = [key for key in keys if key and key != keep_key]
    if not keep_key or not keys:
        raise MemoryRejectedError("Choose one memory to keep and at least one to archive.")
    with _lock:
        memory = _read_memory_unlocked()
        items = memory.get(category, {})
        if not isinstance(items, dict) or keep_key not in items:
            raise MemoryRejectedError(f"No active memory exists at {category}/{keep_key}.")
        missing = [key for key in keys if key not in items]
        if missing:
            raise MemoryRejectedError(
                "These memories are not active and were not changed: " + ", ".join(missing)
            )

        keeper = items[keep_key]
        keeper_entry = dict(keeper) if isinstance(keeper, dict) else {"value": _entry_value(keeper)}
        aliases = _normalise_related(keeper_entry.get("related", [])) + keys
        aliases = _normalise_related(aliases)
        keeper_entry["related"] = aliases
        archive = memory.get("archive", [])
        if not isinstance(archive, list):
            archive = []
        stamp = _now().isoformat(timespec="seconds")
        for key in keys:
            archive.append({
                "category": category,
                "key": key,
                "archived_at": stamp,
                "archived_into": keep_key,
                "entry": items.pop(key),
            })
        items[keep_key] = keeper_entry
        memory["archive"] = archive
        _write_memory_unlocked(memory)
        return (
            f"Archived {len(keys)} {category} memories under {keep_key}; "
            "their complete entries can be restored."
        )


def restore_memory(key: str, category: str | None = None) -> str:
    key = str(key or "").strip()
    if category is not None and category not in CATEGORIES:
        return "Choose a supported memory category."
    if not key:
        return "A memory key or distinctive phrase is required."
    with _lock:
        memory = _read_memory_unlocked()
        archive = memory.get("archive", [])
        if not isinstance(archive, list):
            return f"No archived memory found for: {key}"
        query = key.casefold()
        exact, partial = [], []
        for i, record in enumerate(archive):
            if not isinstance(record, dict) or "entry" not in record:
                continue
            record_category = record.get("category")
            record_key = str(record.get("key") or "")
            if category is not None and record_category != category:
                continue
            value = _entry_value(record["entry"])
            if record_key.casefold() == query or value.casefold() == query:
                exact.append((i, record_category, record_key))
            elif query in record_key.casefold() or query in value.casefold():
                partial.append((i, record_category, record_key))
        matches = exact or partial
        if len(matches) > 1:
            return "More than one archived memory matches: " + ", ".join(
                f"{cat}/{match_key}" for _, cat, match_key in matches[:8]
            ) + ". Narrow the restore request."
        if not matches:
            return f"No archived memory found for: {key}"
        index, category, key = matches[0]
        items = memory.get(category, {})
        if not isinstance(items, dict):
            items = {}
        if key in items:
            return f"Already active: {category}/{key}"
        record = archive.pop(index)
        if "entry" not in record:
            return f"Archived memory at {category}/{key} cannot be restored: its entry is missing."
        items[key] = record["entry"]
        memory[category] = items
        memory["archive"] = archive
        _write_memory_unlocked(memory)
        return f"Restored: {category}/{key}"


# ── Session memory ─────────────────────────────────────────────────────────────

_SESSION_MAX = 3   # safety cap — in practice 0-1 entries after pop


def save_session_summary(summary: str, language: str = "") -> None:
    """Append a 1-2 sentence session summary to long_term.json['sessions']."""
    summary = (summary or "").strip()
    if not summary:
        return
    with _lock:
        memory = _read_memory_unlocked()
        sessions = memory.get("sessions", [])
        entry: dict = {
            "date": _now().date().isoformat(),
            "summary": summary[:280],
        }
        if language:
            entry["language"] = language
        sessions.append(entry)
        memory["sessions"] = sessions[-_SESSION_MAX:]
        _write_memory_unlocked(memory)
    print(f"[Memory] 📝 Session saved ({entry['date']}): {summary[:60]}…")


def pop_last_session() -> dict | None:
    """
    Return AND remove the most recent session entry.
    Calling this consumes the entry so it is never repeated in future briefings.
    """
    with _lock:
        if not MEMORY_PATH.exists():
            return None
        memory = _read_memory_unlocked()
        sessions = memory.get("sessions", [])
        if not isinstance(sessions, list) or not sessions:
            return None
        entry = sessions.pop()
        memory["sessions"] = sessions
        _write_memory_unlocked(memory)
        return entry