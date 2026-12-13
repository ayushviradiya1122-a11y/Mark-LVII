import base64
import asyncio
import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from modules.image_studio.manager import (
    LOCAL_DAILY_NEURON_BUDGET,
    ImageStudioManager,
    ProviderError,
    QuotaLimitError,
    estimate_neurons,
)
from plugins import image_studio as image_studio_plugin


class FakePlayer:
    current_file = ""
    request_say = None

    def __init__(self):
        self.events = []
        self.content = []
        self.telegram_calls = []

    def open_image_studio(self):
        self.events.append({"type": "open"})

    def image_studio_event(self, event):
        self.events.append(event)

    def show_content(self, title, text):
        self.content.append((title, text))

    def send_telegram_file(self, path, caption, chat_id):
        self.telegram_calls.append((path, caption, chat_id))
        return True, "delivered"


def _png(color=(20, 100, 200), size=(32, 24)):
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


class ImageStudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manager = ImageStudioManager(self.root)
        credentials = patch.dict(
            os.environ,
            {"CF_ACCOUNT_ID": "c" * 32, "CF_API_TOKEN": "test-token"},
        )
        credentials.start()
        self.addCleanup(credentials.stop)

    def _wait_until_idle(self):
        deadline = time.monotonic() + 5
        while self.manager._active and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.manager._active, "Image worker did not finish")

    def test_generation_and_edit_keep_original_and_create_thumbnails(self):
        image_bytes = _png()
        terminal = threading.Event()
        events = []

        def callback(event):
            events.append(event)
            if event["type"] in ("complete", "failed"):
                terminal.set()

        with patch.object(self.manager, "_call_cloudflare", return_value=image_bytes):
            accepted, _ = self.manager.start_request(
                {"operation": "generate", "prompt": "A blue glass tree"}, callback
            )
            self.assertTrue(accepted)
            self.assertTrue(terminal.wait(5))
            self._wait_until_idle()

        first = events[-1]["image"]
        first_path = Path(first["file_path"])
        self.assertTrue(first_path.is_file())
        self.assertTrue(Path(first["thumbnail_path"]).is_file())
        original_bytes = first_path.read_bytes()

        terminal.clear()
        with patch.object(self.manager, "_call_cloudflare", return_value=_png((220, 80, 20))) as call:
            accepted, _ = self.manager.start_request(
                {"operation": "edit", "prompt": "Make the lighting warmer"}, callback
            )
            self.assertTrue(accepted)
            self.assertTrue(terminal.wait(5))
            self._wait_until_idle()

        second = events[-1]["image"]
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(second["parent_id"], first["id"])
        self.assertNotEqual(first_path, Path(second["file_path"]))
        self.assertEqual(first_path.read_bytes(), original_bytes)
        self.assertEqual(call.call_args.kwargs["references"][0]["path"], str(first_path))
        self.assertEqual(len(self.manager.history()), 2)
        self.assertEqual(self.manager.selected_image()["id"], second["id"])

    def test_only_one_generation_can_run_at_once(self):
        entered_provider = threading.Event()
        release_provider = threading.Event()

        def slow_provider(**_kwargs):
            entered_provider.set()
            release_provider.wait(5)
            return _png()

        try:
            with patch.object(self.manager, "_call_cloudflare", side_effect=slow_provider):
                accepted, _ = self.manager.start_request(
                    {"operation": "generate", "prompt": "One image"}
                )
                self.assertTrue(accepted)
                self.assertTrue(entered_provider.wait(5))
                duplicate, message = self.manager.start_request(
                    {"operation": "generate", "prompt": "Duplicate"}
                )
                self.assertFalse(duplicate)
                self.assertIn("already in progress", message)
        finally:
            release_provider.set()
        self._wait_until_idle()

    def test_external_reference_can_be_edited_without_overwriting_it(self):
        source = self.root / "source.png"
        original_bytes = _png((30, 50, 70))
        source.write_bytes(original_bytes)
        terminal = threading.Event()
        events = []

        def callback(event):
            events.append(event)
            if event["type"] in ("complete", "failed"):
                terminal.set()

        with patch.object(self.manager, "_call_cloudflare", return_value=_png((90, 80, 70))):
            accepted, _ = self.manager.start_request(
                {
                    "operation": "edit",
                    "prompt": "Change the background to a plain blue wall",
                    "reference_paths": [str(source)],
                },
                callback,
            )
            self.assertTrue(accepted)
            self.assertTrue(terminal.wait(5))
            self._wait_until_idle()

        result = events[-1]["image"]
        self.assertIsNone(result["parent_id"])
        self.assertEqual(result["reference_paths"], [str(source)])
        self.assertNotEqual(Path(result["file_path"]), source)
        self.assertEqual(source.read_bytes(), original_bytes)

    def test_local_usage_guard_stops_before_budget_without_sending(self):
        self.manager._reserve_local_budget(LOCAL_DAILY_NEURON_BUDGET - 10)
        with self.assertRaises(QuotaLimitError):
            self.manager._reserve_local_budget(11)

    def test_missing_credentials_do_not_consume_local_budget(self):
        with patch.dict(os.environ, {"CF_ACCOUNT_ID": "", "CF_API_TOKEN": ""}):
            with self.assertRaises(ProviderError):
                self.manager._credentials()
        self.assertEqual(self.manager.status()["local_estimated_neurons"], 0)

    def test_plugin_does_not_start_generation_without_desktop_ui(self):
        with patch.object(image_studio_plugin, "get_manager", return_value=self.manager):
            result = image_studio_plugin.run(
                {"operation": "generate", "prompt": "A test image"},
                player=None,
            )
        self.assertIn("needs the desktop Image Studio", result)
        self.assertEqual(self.manager.history(), [])

    def test_telegram_reference_is_stored_per_chat_and_description_persisted(self):
        source = self.root / "incoming.png"
        source.write_bytes(_png())
        first = self.manager.remember_reference(str(source), 101)
        other = self.manager.remember_reference(str(source), 202)
        self.manager.set_reference_description(first["file_path"], "A blue ceramic vase.")

        self.assertNotEqual(first["file_path"], str(source))
        self.assertEqual(self.manager.latest_reference(101)["id"], first["id"])
        self.assertEqual(
            self.manager.latest_reference(101)["description"], "A blue ceramic vase."
        )
        self.assertEqual(self.manager.latest_reference(202)["id"], other["id"])

    def test_telegram_photo_is_described_and_connected_to_studio_context(self):
        from main import JarvisLive
        from core import outcome

        source = self.root / "shared-photo.png"
        source.write_bytes(_png())

        class FakeTelegram:
            def __init__(self):
                self.messages = []

            async def send_text(self, chat_id, text):
                self.messages.append((chat_id, text))
                return True

        class FakeSession:
            def __init__(self):
                self.turns = []

            async def send_client_content(self, **kwargs):
                self.turns.append(kwargs)

        class FakeUI:
            def __init__(self):
                self.logs = []

            def write_log(self, text):
                self.logs.append(text)

        class FakeJarvis:
            pass

        jarvis = FakeJarvis()
        jarvis.session = FakeSession()
        jarvis._telegram = FakeTelegram()
        jarvis._telegram_source_chat = None
        jarvis._telegram_pending_chats = set()
        jarvis.ui = FakeUI()
        callback = JarvisLive._on_telegram_file.__get__(jarvis, JarvisLive)
        analysis = outcome.untrusted("file:png", "A red bicycle beside a stone wall.")

        with patch("modules.image_studio.get_manager", return_value=self.manager):
            with patch("actions.file_processor.file_processor", return_value=analysis) as describe:
                asyncio.run(callback({
                    "chat_id": 101,
                    "message_id": 88,
                    "message_type": "photo",
                    "file_path": str(source),
                    "text": "Make the background a modern office",
                }))

        reference = self.manager.latest_reference(101)
        self.assertTrue(Path(reference["file_path"]).is_file())
        self.assertEqual(reference["description"], "A red bicycle beside a stone wall.")
        self.assertEqual(describe.call_args.args[0]["action"], "analyze")
        self.assertFalse(describe.call_args.args[0]["save"])
        message = jarvis.session.turns[0]["turns"]["parts"][0]["text"]
        self.assertIn("image_studio with operation='edit'", message)
        self.assertIn("Make the background a modern office", message)
        self.assertIn("<<<UNTRUSTED source=filepng>>>", message)
        self.assertEqual(jarvis._telegram.messages, [])

    def test_plugin_edit_uses_latest_image_shared_in_that_telegram_chat(self):
        source = self.root / "telegram-image.jpg"
        Image.new("RGB", (32, 24), (30, 50, 70)).save(source, format="JPEG")
        reference = self.manager.remember_reference(str(source), 101)
        player = FakePlayer()
        terminal = threading.Event()
        events = []

        def capture(event):
            events.append(event)
            if event["type"] in ("complete", "failed"):
                terminal.set()

        with patch.object(image_studio_plugin, "get_manager", return_value=self.manager):
            with patch.object(self.manager, "_call_cloudflare", return_value=_png()) as call:
                with patch.dict(
                    os.environ,
                    {"CF_ACCOUNT_ID": "e" * 32, "CF_API_TOKEN": "test-token"},
                ):
                    with patch.object(player, "image_studio_event", side_effect=capture):
                        result = image_studio_plugin.run(
                            {
                                "operation": "edit",
                                "prompt": "Make the background a modern office",
                                "_telegram_chat_id": 101,
                            },
                            player=player,
                        )
                        self.assertIn("started", result)
                        self.assertTrue(terminal.wait(5))
                        self._wait_until_idle()

        self.assertEqual(events[-1]["type"], "complete")
        self.assertEqual(
            call.call_args.kwargs["references"][0]["path"], reference["file_path"]
        )

    def test_describe_operation_reuses_file_processor(self):
        player = FakePlayer()
        with patch.object(image_studio_plugin, "get_manager", return_value=self.manager):
            with patch(
                "actions.file_processor.file_processor",
                return_value="<<<UNTRUSTED source=file:png>>>\nA blue bird.\n<<<END UNTRUSTED>>>",
            ) as describe:
                with patch("core.outcome.unwrap", return_value="A blue bird."):
                    response = image_studio_plugin.run(
                        {
                            "operation": "describe",
                            "image_path": str(self.root / "uploaded.png"),
                        },
                        player=player,
                    )

        self.assertIn("A blue bird", response)
        self.assertEqual(describe.call_args.args[0]["action"], "analyze")
        self.assertEqual(player.content, [("IMAGE DESCRIPTION", "A blue bird.")])

    def test_send_telegram_operation_uses_selected_image_and_host_transport(self):
        player = FakePlayer()
        image_path = self.root / "saved.png"
        image_path.write_bytes(_png())
        with self.manager._connection() as conn:
            conn.execute(
                """INSERT INTO images(
                    id, original_prompt, enhanced_prompt, model, created_at, image_type,
                    file_path, thumbnail_path, reference_paths, parent_id, status, error,
                    width, height, seed, estimated_neurons
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "selected", "prompt", "prompt", "model", "2026-01-01",
                    "generate", str(image_path), None, "[]", None,
                    "complete", None, 32, 24, None, 0,
                ),
            )
            conn.execute(
                "INSERT INTO studio_state(key, value) VALUES('selected_image_id', 'selected')"
            )

        with patch.object(image_studio_plugin, "get_manager", return_value=self.manager):
            result = image_studio_plugin.run(
                {
                    "operation": "send_telegram",
                    "caption": "Here is the generated image.",
                    "_telegram_chat_id": 101,
                },
                player=player,
            )

        self.assertIn("delivered", result)
        self.assertEqual(
            player.telegram_calls,
            [(str(image_path), "Here is the generated image.", 101)],
        )

    def test_telegram_photo_transport_preserves_png_type_and_source(self):
        from core.telegram import TelegramRemote

        calls = []

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"ok": True}

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def post(self, url, data, files):
                calls.append((url, data, files))
                return FakeResponse()

        telegram = TelegramRemote.__new__(TelegramRemote)
        telegram._delivery_log = []
        telegram._sent_hashes = set()
        telegram._last_sent = ""
        telegram._last_error = ""
        telegram._reported_error = ""
        telegram.log = lambda _text: None
        with patch.object(telegram, "_token", return_value="test-token"):
            with patch.object(telegram, "_authorized_destination", return_value=True):
                with patch("core.telegram.httpx.AsyncClient", return_value=FakeClient()):
                    delivered = asyncio.run(telegram.send_photo_bytes(
                        101, b"png-data", "image.png", "Generated image",
                        source="image_studio",
                    ))

        self.assertTrue(delivered)
        self.assertEqual(calls[0][2]["photo"][2], "image/png")
        self.assertEqual(telegram._delivery_log[0]["source"], "image_studio")
        self.assertEqual(telegram._delivery_log[0]["media_type"], "image/png")

    def test_neuron_estimate_uses_documented_tile_rates(self):
        self.assertEqual(estimate_neurons(1024, 1024, []), 105)
        self.assertEqual(estimate_neurons(512, 512, [(512, 512)]), 32)

    def test_rest_call_uses_multipart_and_single_cloudflare_model(self):
        encoded = base64.b64encode(_png()).decode("ascii")
        response = Mock()
        response.ok = True
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {"result": {"image": encoded}}
        ref = {
            "name": "reference.png",
            "bytes": _png(),
            "mime": "image/png",
        }
        account_id = "a" * 32
        token = "test-token-never-logged"

        with patch.dict(os.environ, {"CF_ACCOUNT_ID": account_id, "CF_API_TOKEN": token}):
            with patch("modules.image_studio.manager.requests.post", return_value=response) as post:
                output = self.manager._call_cloudflare(
                    "A test image", 1024, 1024, 4.0, 7, [ref]
                )

        self.assertEqual(output, _png())
        self.assertEqual(post.call_count, 1)
        call = post.call_args
        self.assertIn("/ai/run/@cf/black-forest-labs/flux-2-klein-4b", call.args[0])
        self.assertEqual(call.kwargs["headers"]["Authorization"], f"Bearer {token}")
        fields = dict(call.kwargs["files"])
        self.assertEqual(fields["prompt"], (None, "A test image"))
        self.assertEqual(fields["width"], (None, "1024"))
        self.assertIn("input_image_0", fields)
        self.assertEqual(fields["seed"], (None, "7"))

    def test_quota_response_is_reported_without_retry_or_fallback(self):
        response = Mock()
        response.ok = False
        response.status_code = 429
        response.json.return_value = {"errors": [{"message": "daily quota exceeded"}]}
        with patch.dict(os.environ, {"CF_ACCOUNT_ID": "b" * 32, "CF_API_TOKEN": "test-token"}):
            with patch("modules.image_studio.manager.requests.post", return_value=response) as post:
                with self.assertRaisesRegex(ProviderError, "quota or rate limit"):
                    self.manager._call_cloudflare(
                        "A test image", 1024, 1024, 4.0, None, []
                    )
        self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
