import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gui.window import MainWindow


class FileSelectorSendTests(unittest.TestCase):
    def test_selecting_file_or_folder_does_not_send_a_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file_path = root / "notes.txt"
            file_path.write_text("test", encoding="utf-8")
            folder_path = root / "project"
            folder_path.mkdir()

            for path in (file_path, folder_path):
                hint = Mock()
                log = Mock()
                send = Mock()
                window = SimpleNamespace(
                    _current_file=None,
                    _drop_zone=SimpleNamespace(_folder_files=3),
                    _file_hint=hint,
                    _log=SimpleNamespace(append_log=log),
                    on_text_command=send,
                )

                MainWindow._on_file_selected(window, str(path))

                self.assertEqual(window._current_file, str(path))
                hint.setText.assert_called_once()
                log.assert_called_once()
                send.assert_not_called()
                self.assertIn("waiting for Send", log.call_args.args[0])

    def test_send_includes_selected_attachment_with_the_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "notes.txt"
            path.write_text("test", encoding="utf-8")
            input_field = SimpleNamespace(text=lambda: "Summarize this file")
            input_field.clear = Mock()
            sent = Mock()
            window = SimpleNamespace(
                _input=input_field,
                _drop_zone=SimpleNamespace(current_file=lambda: str(path)),
                _command_history=[],
                _command_history_index=None,
                _command_history_draft="",
                _log=SimpleNamespace(append_log=Mock()),
                on_text_command=sent,
            )

            class ImmediateThread:
                def __init__(self, target, args, daemon):
                    self.target = target
                    self.args = args

                def start(self):
                    self.target(*self.args)

            with patch("gui.window.threading.Thread", ImmediateThread):
                MainWindow._send(window)

            sent.assert_called_once()
            command = sent.call_args.args[0]
            self.assertIn(f"Attached file: {path}", command)
            self.assertIn("User instruction: Summarize this file", command)
            input_field.clear.assert_called_once()
            self.assertEqual(window._command_history, ["Summarize this file"])

    def test_empty_prompt_does_not_send_selected_attachment(self):
        sent = Mock()
        window = SimpleNamespace(
            _input=SimpleNamespace(text=lambda: ""),
            _drop_zone=SimpleNamespace(current_file=lambda: "unused.txt"),
            on_text_command=sent,
        )

        MainWindow._send(window)

        sent.assert_not_called()

    def test_send_without_attachment_keeps_the_plain_prompt_unchanged(self):
        input_field = SimpleNamespace(text=lambda: "How are you?")
        input_field.clear = Mock()
        sent = Mock()
        window = SimpleNamespace(
            _input=input_field,
            _drop_zone=SimpleNamespace(current_file=lambda: None),
            _command_history=[],
            _command_history_index=None,
            _command_history_draft="",
            _log=SimpleNamespace(append_log=Mock()),
            on_text_command=sent,
        )

        class ImmediateThread:
            def __init__(self, target, args, daemon):
                self.target = target
                self.args = args

            def start(self):
                self.target(*self.args)

        with patch("gui.window.threading.Thread", ImmediateThread):
            MainWindow._send(window)

        sent.assert_called_once_with("How are you?")


if __name__ == "__main__":
    unittest.main()
