"""Offline unit tests; model and UI dependencies are mocked, not benchmarked."""
import importlib.util
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class FakeTokenizer:
    bos_token_id = 0
    eos_token_id = 2
    pad_token_id = 1

    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, items, **kwargs):
        return " ".join(items)

    def __call__(self, text, **kwargs):
        class Batch(dict):
            def to(self, device):
                return self
        return Batch(input_ids=SimpleNamespace(shape=(1, len(text.split()) + 2)))


def load_app():
    fake_gradio = SimpleNamespace(Error=ValueError)
    fake_torch = SimpleNamespace(inference_mode=nullcontext)
    fake_transformers = SimpleNamespace(
        AutoModelForSeq2SeqLM=Mock(), AutoTokenizer=Mock(),
        GenerationConfig=lambda **kw: SimpleNamespace(**kw)
    )
    spec = importlib.util.spec_from_file_location("summarai_offline", APP_PATH)
    app = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "gradio": fake_gradio, "torch": fake_torch, "transformers": fake_transformers
    }):
        spec.loader.exec_module(app)
    app.tokenizer = FakeTokenizer()
    app.model = SimpleNamespace(config=SimpleNamespace(decoder_start_token_id=2))
    app.device = "cpu"
    return app


class SummarAITests(unittest.TestCase):
    def setUp(self):
        self.app = load_app()

    def test_compression(self):
        with patch.object(self.app, "summarize", return_value="one two"):
            self.assertEqual(self.app.summarize_with_stats("one two three four"), (
                "one two", 4, 2, "50.00%"
            ))

    def test_callback_resets_previous_download(self):
        with patch.object(self.app, "summarize", return_value="one"):
            self.assertEqual(self.app.generate_for_ui("one two", "Short"), (
                "one", 2, 1, "50.00%", None
            ))

    def test_empty_and_invalid_mode(self):
        for text, mode in [("  ", "Short"), ("some words", "Unknown")]:
            with self.subTest(text=text, mode=mode), self.assertRaises(ValueError):
                self.app.summarize(text, mode)

    def test_oversized_document(self):
        self.app.MAX_DOCUMENT_TOKENS = 5
        with self.assertRaisesRegex(ValueError, "input tokens"):
            self.app.summarize("one two three four five six")

    def test_oversized_characters(self):
        self.app.MAX_DOCUMENT_CHARS = 3
        with self.assertRaisesRegex(ValueError, "characters"):
            self.app.summarize("longer")

    def test_recursive_chunking_and_final_mode(self):
        self.app.CHUNK_SIZE = 4
        calls = []
        def compress(text, length):
            calls.append((len(text.split()), length))
            return " ".join(text.split()[:2])

        with patch.object(self.app, "summarize_chunk", side_effect=compress):
            result = self.app.summarize(" ".join(["word"] * 17), "Long")

        self.assertEqual(result, "word word")
        self.assertTrue(all(n <= 4 for n, _ in calls))
        self.assertTrue(all(mode == "Medium" for _, mode in calls[:-1]))
        self.assertEqual(calls[-1][1], "Long")
        self.assertGreater(len(calls), 6)  # More than one hierarchical pass.

    def test_no_progress_guard(self):
        self.app.CHUNK_SIZE = 4
        with patch.object(self.app, "summarize_chunk", side_effect=lambda text, mode: text):
            with self.assertRaisesRegex(RuntimeError, "compress"):
                self.app.summarize("one two three four five")

    def test_short_generation_and_sentence_cleanup(self):
        self.app.model.generate = Mock(return_value=[["First.", "Next.", "Incomplete"]])
        result = self.app.summarize_chunk(" ".join(["word"] * 100), "Short")
        self.assertEqual(result, "First. Next.")
        config = self.app.model.generate.call_args.kwargs["generation_config"]
        self.assertEqual(config.max_length, 41)
        self.assertEqual(config.min_length, 16)
        self.assertFalse(hasattr(config, "max_new_tokens"))

    def test_very_short_text(self):
        self.assertEqual(self.app.summarize("Hello world."), "Hello world.")

    def test_download_utf8_and_unique_path(self):
        with tempfile.TemporaryDirectory() as directory:
            counter = iter(["one", "two"])
            def make_subdir(**kwargs):
                path = Path(directory) / next(counter)
                path.mkdir()
                return str(path)
            with patch.object(self.app.tempfile, "mkdtemp", side_effect=make_subdir):
                first = Path(self.app.download_summary("Résumé — hello."))
                second = Path(self.app.download_summary("Different summary."))
            self.assertNotEqual(first, second)
            self.assertEqual(first.name, "SummarAI_Summary.txt")
            self.assertEqual(first.read_text(encoding="utf-8"), "Résumé — hello.")
            self.assertEqual(second.read_text(encoding="utf-8"), "Different summary.")
        with self.assertRaises(ValueError):
            self.app.download_summary("")


if __name__ == "__main__":
    unittest.main()
