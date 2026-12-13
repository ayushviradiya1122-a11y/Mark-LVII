import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from actions.file_controller import create_file, create_folder
from core.user_paths import desktop_dir


class DesktopPathTests(unittest.TestCase):
    @unittest.skipUnless(platform.system() == "Windows", "Windows known-folder test")
    def test_desktop_resolves_to_existing_shell_folder(self):
        resolved = desktop_dir()

        self.assertTrue(resolved.is_absolute())
        self.assertTrue(resolved.is_dir())

    def test_file_controller_creates_desktop_file_in_resolved_folder(self):
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as temp:
            resolved_desktop = Path(temp)
            target = resolved_desktop / "jarvis-created.txt"
            with patch(
                "actions.file_controller.desktop_dir",
                return_value=resolved_desktop,
            ):
                with patch("actions.file_controller.push_undo"):
                    result = create_file(
                        path="desktop",
                        name=target.name,
                        content="created in the configured Desktop",
                    )
                    folder_target = resolved_desktop / "jarvis-created-folder"
                    folder_result = create_folder(
                        path="desktop",
                        name=folder_target.name,
                    )

            self.assertIn("File created:", result)
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "created in the configured Desktop",
            )
            self.assertIn("Folder created:", folder_result)
            self.assertTrue(folder_target.is_dir())


if __name__ == "__main__":
    unittest.main()
