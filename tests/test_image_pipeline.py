import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw
from google.genai import types

from actions.file_processor import IMAGE_DESCRIPTION_PROMPT, file_processor
from core import gemini, outcome
from core.image_payload import image_payload
from providers.llm_openai import parts_to_openai


DESCRIPTION_PROMPT = (
    "Describe the red square, blue circle, and green triangle, including their "
    "positions and the white background."
)


def _scene_png() -> bytes:
    image = Image.new("RGB", (512, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 70, 130, 170), fill="red")
    draw.ellipse((206, 70, 306, 170), fill="blue")
    draw.polygon(((380, 170), (430, 70), (480, 170)), fill="green")
    output = io.BytesIO()
    image.save(output, format="PNG")
    image.close()
    return output.getvalue()


class ImagePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image_path = Path(self.temp.name) / "scene.png"
        self.image_path.write_bytes(_scene_png())

    def test_live_converter_encodes_pillow_image_with_real_pixels_and_mime(self):
        with Image.open(self.image_path) as image:
            parts = gemini._to_live_parts([DESCRIPTION_PROMPT, image])

        self.assertEqual(parts[0], {"text": DESCRIPTION_PROMPT})
        self.assertIsInstance(parts[1], types.Part)
        self.assertEqual(parts[1].inline_data.mime_type, "image/png")
        self.assertIsInstance(parts[1].inline_data.data, bytes)
        self.assertGreater(len(parts[1].inline_data.data), 0)
        with Image.open(io.BytesIO(parts[1].inline_data.data)) as encoded:
            self.assertEqual(encoded.getpixel((60, 100)), (255, 0, 0))
            self.assertEqual(encoded.getpixel((256, 120)), (0, 0, 255))
            self.assertEqual(encoded.getpixel((430, 140)), (0, 128, 0))
            self.assertEqual(encoded.getpixel((5, 5)), (255, 255, 255))

    def test_live_request_contains_image_part_alongside_instruction(self):
        captured = {}

        async def fake_live_turn(parts, system, key, timeout_s):
            captured["parts"] = parts
            return "The image contains three colored shapes."

        with Image.open(self.image_path) as image:
            with patch.object(gemini, "_provider_rungs", return_value=()):
                with patch.object(gemini, "usable_rungs", return_value=(gemini.LIVE,)):
                    with patch.object(gemini, "_live_turn", new=fake_live_turn):
                        response = gemini.call(
                            [DESCRIPTION_PROMPT, image],
                            tier=gemini.SMART,
                            key="mock-key",
                        )

        self.assertEqual(response.text, "The image contains three colored shapes.")
        self.assertEqual(captured["parts"][0], {"text": DESCRIPTION_PROMPT})
        image_parts = [
            part for part in captured["parts"]
            if getattr(part, "inline_data", None) is not None
        ]
        self.assertEqual(len(image_parts), 1)
        self.assertEqual(image_parts[0].inline_data.mime_type, "image/png")
        self.assertTrue(image_parts[0].inline_data.data)

    def test_openai_compatible_converter_preserves_image_pixels(self):
        with Image.open(self.image_path) as image:
            content = parts_to_openai([DESCRIPTION_PROMPT, image])

        self.assertEqual(content[0], {"type": "text", "text": DESCRIPTION_PROMPT})
        url = content[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        encoded = base64.b64decode(url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(encoded)) as converted:
            self.assertEqual(converted.getpixel((60, 100)), (255, 0, 0))
            self.assertEqual(converted.getpixel((256, 120)), (0, 0, 255))
            self.assertEqual(converted.getpixel((430, 140)), (0, 128, 0))
            self.assertEqual(converted.getpixel((5, 5)), (255, 255, 255))

    def test_provider_without_verified_vision_fails_before_completion(self):
        class TextOnlyProvider:
            model = "text-only-test"
            caps = {"vision": False}

            def ensure_vision_known(self):
                return False

            def complete(self, *args, **kwargs):
                raise AssertionError("text-only provider must not receive the image")

        with Image.open(self.image_path) as image:
            with patch("memory.config_manager.get_provider_config", return_value={"model": "text-only-test"}):
                with patch("providers.registry.missing_fields", return_value=[]):
                    with patch("providers.registry.build", return_value=TextOnlyProvider()):
                        with self.assertRaisesRegex(
                            RuntimeError, "not supported or verified"
                        ):
                            gemini._provider_call(
                                "prov:test-provider",
                                [DESCRIPTION_PROMPT, image],
                                None,
                                1000,
                            )

    def test_missing_image_data_fails_before_any_model_request(self):
        missing_image = {
            "inline_data": {"mime_type": "image/png", "data": ""}
        }
        with patch.object(gemini, "_live_call") as live_call:
            with patch.object(gemini, "client") as rest_client:
                with self.assertRaisesRegex(ValueError, "no image data"):
                    gemini.call(
                        [DESCRIPTION_PROMPT, missing_image],
                        tier=gemini.SMART,
                        key="mock-key",
                    )
        live_call.assert_not_called()
        rest_client.assert_not_called()

    def test_rgba_and_large_images_are_handled_explicitly(self):
        rgba = Image.new("RGBA", (2, 2), (220, 30, 40, 128))
        data, mime = image_payload(rgba)
        self.assertEqual(mime, "image/png")
        with Image.open(io.BytesIO(data)) as converted:
            self.assertEqual(converted.getpixel((0, 0)), (220, 30, 40, 128))

        with patch("core.image_payload.MAX_BASE64_IMAGE_BYTES", 8):
            with self.assertRaisesRegex(ValueError, "too large"):
                image_payload(rgba)
        rgba.close()

    def test_long_image_description_is_saved_without_truncating_response(self):
        long_text = "The visible objects are described with specific detail. " * 20
        captured = {}

        class FakeModel:
            def generate_content(self, contents):
                captured["contents"] = contents
                return SimpleNamespace(text=long_text)

        with patch("actions.file_processor._gemini_client", return_value=FakeModel()):
            result = file_processor({
                "file_path": str(self.image_path),
                "action": "analyze",
            })

        delivered = outcome.unwrap(result)
        self.assertIn(long_text.rstrip(), delivered)
        self.assertIn("Full result saved to:", delivered)
        self.assertEqual(captured["contents"][0], IMAGE_DESCRIPTION_PROMPT)
        self.assertTrue(self.image_path.with_name("scene_result.txt").is_file())


if __name__ == "__main__":
    unittest.main()
