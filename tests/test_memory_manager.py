import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory import memory_manager
from providers.engine_pipeline import PipelineEngine


class MemoryManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "long_term.json"
        self.path.write_text("{}", encoding="utf-8")
        self.path_patch = patch.object(memory_manager, "MEMORY_PATH", self.path)
        self.path_patch.start()

    def tearDown(self):
        self.path_patch.stop()
        self.temp.cleanup()

    def test_legacy_store_without_new_root_fields_remains_readable(self):
        self.path.write_text(
            json.dumps({"identity": {"name": {"value": "Sam"}}}),
            encoding="utf-8",
        )

        loaded = memory_manager.load_memory()

        self.assertEqual(memory_manager._entry_value(loaded["identity"]["name"]), "Sam")
        self.assertEqual(loaded["sessions"], [])
        self.assertEqual(loaded["tombstones"], [])
        self.assertIn("technical_knowledge", loaded)

    def test_updates_keep_old_values_in_history_and_metadata(self):
        memory_manager.remember(
            "favorite_tool", "A", category="preferences", importance=0.9,
            confidence=0.95, project="JARVIS", related=["python"],
        )
        original_id = memory_manager.load_memory()["preferences"]["favorite_tool"]["id"]
        memory_manager.remember("favorite_tool", "B", category="preferences")

        entry = memory_manager.load_memory()["preferences"]["favorite_tool"]
        self.assertEqual(entry["id"], original_id)
        self.assertEqual(entry["value"], "B")
        self.assertEqual(entry["history"][0]["value"], "A")
        self.assertEqual(entry["importance"], 0.9)
        self.assertEqual(entry["confidence"], 0.95)
        self.assertEqual(entry["project"], "JARVIS")
        self.assertEqual(entry["related"], ["python"])

    def test_credentials_are_rejected_and_sensitive_facts_need_explicit_request(self):
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember("api_key", "sample-secret-123", category="notes")
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember(
                "api_key", "sample-secret-123", category="notes",
                user_text="Please remember my API key sample-secret-123.",
            )
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember(
                "health_status", "The user has diabetes", category="notes",
            )
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.update_memory({
                "notes": {
                    "health_status": {
                        "value": "The user has diabetes",
                        "explicit_user_request": True,
                    }
                }
            })
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember(
                "health_status", "The user has diabetes", category="notes",
                user_text="I was diagnosed with diabetes.",
            )
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember(
                "health_status", "The user has diabetes", category="notes",
                user_text=(
                    "Please remember my favorite color is blue. "
                    "I was diagnosed with diabetes."
                ),
            )
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember(
                "political_affiliation", "The user supports Party X",
                category="notes",
                user_text="Please remember my political affiliation.",
            )

        memory_manager.remember(
            "health_status", "The user has diabetes", category="notes",
            user_text="Please remember that my health status is diabetes.",
        )
        self.assertIn(
            "health_status",
            memory_manager.load_memory()["notes"],
        )

    def test_forgotten_fact_is_not_recreated_without_new_explicit_request(self):
        memory_manager.remember("coffee", "black", category="preferences")
        self.assertIn("Forgotten", memory_manager.forget("coffee", "preferences"))

        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember("coffee", "black", category="preferences")
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.update_memory(
                {"preferences": {"coffee": {"value": "black"}}}
            )

        memory_manager.remember(
            "coffee", "black", category="preferences",
            user_text="Please remember that my coffee is black.",
        )
        memory = memory_manager.load_memory()
        self.assertEqual(memory["preferences"]["coffee"]["value"], "black")
        self.assertEqual(memory["tombstones"], [])

    def test_secret_in_metadata_is_rejected_without_persisting_it(self):
        secret = "sample-secret-123"
        with self.assertRaises(memory_manager.MemoryRejectedError):
            memory_manager.remember(
                "provider_setup", "Configured locally", category="notes",
                reason=f"api_key={secret}",
            )

        self.assertNotIn(secret, self.path.read_text(encoding="utf-8"))

    def test_ambiguous_natural_forget_does_not_remove_anything(self):
        memory_manager.remember("favorite_food", "pizza", category="preferences")
        memory_manager.remember("favorite_snack", "pizza", category="preferences")

        result = memory_manager.forget("pizza")

        self.assertIn("Nothing was changed", result)
        self.assertEqual(len(memory_manager.load_memory()["preferences"]), 2)

    def test_project_and_related_terms_participate_in_recall(self):
        memory_manager.remember(
            "deployment", "Use the staging server", category="workflows",
            project="Orion", related=["release", "rollout"],
        )

        result = memory_manager.search_memory("rollout")

        self.assertIn("workflows/deployment", result)
        self.assertIn("[Orion]", result)

    def test_consolidation_archives_complete_entries_and_restores_them(self):
        memory_manager.remember(
            "favorite_drink", "tea", category="preferences",
            importance=0.8, confidence=0.9,
        )
        memory_manager.remember(
            "preferred_beverage", "tea", category="preferences",
            importance=0.6, confidence=0.7,
        )

        result = memory_manager.consolidate_memory(
            "preferences", "favorite_drink", ["preferred_beverage"],
        )
        archived = memory_manager.load_memory()
        self.assertIn("Archived 1", result)
        self.assertNotIn("preferred_beverage", archived["preferences"])
        self.assertEqual(archived["archive"][0]["entry"]["value"], "tea")
        self.assertIn("preferred_beverage", archived["preferences"]["favorite_drink"]["related"])

        self.assertIn(
            "Restored",
            memory_manager.restore_memory("preferred_beverage", "preferences"),
        )
        restored = memory_manager.load_memory()
        self.assertEqual(restored["preferences"]["preferred_beverage"]["value"], "tea")
        self.assertEqual(restored["archive"], [])

    def test_cloud_merge_preserves_metadata_and_rejects_stale_resurrection(self):
        from core.cloud import Runtime

        class State:
            def __init__(self, deltas):
                self.deltas = deltas

            def memory_deltas_after(self, _sequence):
                return self.deltas, len(self.deltas)

        category, key, value = "preferences", "favorite_drink", "tea"
        forgotten_at = "2026-01-02T00:00:00+00:00"
        tombstone = {
            "fingerprint": memory_manager._memory_fingerprint(category, key, value),
            "category": category,
            "key": key,
            "forgotten_at": forgotten_at,
        }
        stale_entry = {
            "value": value,
            "importance": 0.9,
            "confidence": 0.95,
            "explicit_user_request": True,
            "consent_at": "2026-01-03T00:00:00+00:00",
        }
        stale_delta = {
            "op": "set", "category": category, "key": key, "value": value,
            "data": stale_entry, "updated": "2026-01-01",
        }
        runtime = object.__new__(Runtime)
        runtime.state = State([stale_delta])
        runtime._merge_memory({
            category: {},
            "tombstones": [tombstone],
        }, 0)
        after_stale = memory_manager.load_memory()
        self.assertNotIn(key, after_stale[category])
        self.assertEqual(after_stale["tombstones"], [tombstone])

        fresh_entry = dict(
            stale_entry,
            consent_at="2026-01-03T00:00:01+00:00",
            consent_verified_by="user_message",
        )
        runtime.state = State([dict(stale_delta, data=fresh_entry)])
        runtime._merge_memory({
            category: {},
            "tombstones": [tombstone],
        }, 0)
        after_fresh = memory_manager.load_memory()
        self.assertEqual(after_fresh[category][key]["importance"], 0.9)
        self.assertEqual(after_fresh["tombstones"], [])

    def test_cloud_save_requires_consent_in_raw_telegram_message(self):
        from core.cloud import ToolBox

        class State:
            def __init__(self):
                self.deltas = []

            def add_memory_delta(self, *args, **kwargs):
                self.deltas.append((args, kwargs))

        runtime = object.__new__(ToolBox)
        runtime.state = State()
        args = {
            "category": "notes",
            "key": "health_status",
            "value": "The user has diabetes",
            "explicit_user_request": True,
        }
        with self.assertRaises(memory_manager.MemoryRejectedError):
            runtime._t_save_memory(args, {"user_text": "I was diagnosed with diabetes."})
        self.assertNotIn("health_status", memory_manager.load_memory()["notes"])

        result = runtime._t_save_memory(
            args,
            {"user_text": "Please remember that my health status is diabetes."},
        )
        self.assertIn("saved silently", result)
        self.assertTrue(runtime.state.deltas)
        self.assertTrue(
            memory_manager.load_memory()["notes"]["health_status"]["explicit_user_request"]
        )

    def test_corrupt_store_is_backed_up_before_a_successful_replacement(self):
        self.path.write_text("{invalid json", encoding="utf-8")

        memory_manager.remember("favorite_color", "blue", category="preferences")

        backups = list(self.path.parent.glob("long_term.corrupt-*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "{invalid json")
        self.assertEqual(
            memory_manager.load_memory()["preferences"]["favorite_color"]["value"],
            "blue",
        )

    def test_size_limit_rejects_write_without_removing_existing_data(self):
        memory_manager.remember("favorite_color", "blue", category="preferences")
        with patch.object(memory_manager, "MEMORY_MAX_CHARS", 20):
            with self.assertRaises(memory_manager.MemoryStoreError):
                memory_manager.remember("favorite_food", "pizza", category="preferences")

        stored = memory_manager.load_memory()["preferences"]
        self.assertEqual(stored["favorite_color"]["value"], "blue")
        self.assertNotIn("favorite_food", stored)

    def test_pipeline_uses_configured_context_window_with_safe_fallback(self):
        sized = PipelineEngine(type("LLM", (), {"context_window": 32_000})())
        fallback = PipelineEngine(type("LLM", (), {})())

        self.assertEqual(sized._history_chars, 51_200)
        self.assertEqual(fallback._history_chars, 24_000)


if __name__ == "__main__":
    unittest.main()
