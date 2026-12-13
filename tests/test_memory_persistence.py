import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from actions import background_monitor
from gui.overlays import _MEMORY_PRIVACY_STATEMENT
from memory import memory_manager


class MemoryPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "long_term.json"
        self.path.write_text("{}", encoding="utf-8")
        self.path_patch = patch.object(memory_manager, "MEMORY_PATH", self.path)
        self.path_patch.start()

    def tearDown(self):
        self.path_patch.stop()
        self.temp.cleanup()

    def test_monitor_save_uses_shared_safe_persistence_helper(self):
        with patch.object(
            memory_manager,
            "update_auxiliary_memory",
            wraps=memory_manager.update_auxiliary_memory,
        ) as update_auxiliary, patch.object(
            memory_manager,
            "_write_memory_unlocked",
            wraps=memory_manager._write_memory_unlocked,
        ) as atomic_write:
            background_monitor._save({"weather": {"topic": "weather"}})

        update_auxiliary.assert_called_once_with(
            "monitors", {"weather": {"topic": "weather"}},
        )
        atomic_write.assert_called_once()
        self.assertIn("monitors", json.loads(self.path.read_text(encoding="utf-8")))

    def test_monitor_update_preserves_unrelated_memory_entries(self):
        memory_manager.remember("preferred_language", "English", category="identity")

        background_monitor._save({"weather": {"topic": "weather"}})

        memory = memory_manager.load_memory()
        self.assertEqual(memory["identity"]["preferred_language"]["value"], "English")
        self.assertEqual(memory["monitors"]["weather"]["topic"], "weather")

    def test_stale_monitor_snapshot_cannot_overwrite_a_concurrent_memory_update(self):
        stale = memory_manager.load_memory()
        memory_manager.remember("preferred_language", "English", category="identity")

        with patch.object(memory_manager, "load_memory", return_value=stale):
            background_monitor._save({"weather": {"topic": "weather"}})

        memory = memory_manager.load_memory()
        self.assertEqual(memory["identity"]["preferred_language"]["value"], "English")
        self.assertEqual(memory["monitors"]["weather"]["topic"], "weather")

    def test_overlay_explains_local_storage_and_optional_sync(self):
        statement = _MEMORY_PRIVACY_STATEMENT.casefold()

        self.assertIn("stored locally", statement)
        self.assertIn("device is paired", statement)
        self.assertIn("synchronization is enabled", statement)
        self.assertIn("may sync", statement)
        self.assertNotIn("always", statement)


if __name__ == "__main__":
    unittest.main()
