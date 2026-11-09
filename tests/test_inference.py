import threading
import time
import unittest
from unittest.mock import patch

import torch
from transformers import BatchEncoding

from inference import MERGED_FILES, InferenceRuntime


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return BatchEncoding({"input_ids": torch.tensor([[0, 0]])})

    def decode(self, tokens, **kwargs):
        return "".join({1: "Hello ", 2: "Alex ", 3: "friend "}.get(int(t), "") for t in tokens)


class Model:
    device = "cpu"

    def __init__(self, *, fail=False, slow=False):
        self.fail = fail
        self.slow = slow
        self.started = threading.Event()
        self.finished = threading.Event()
        self.active = 0
        self.peak_active = 0
        self.kwargs = []

    def generate(self, **kwargs):
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        self.kwargs.append(kwargs)
        self.started.set()
        try:
            if self.fail:
                raise RuntimeError("native generation failed")
            kwargs["streamer"].put(kwargs["input_ids"])
            for token in ([1, 2, 3] * (500 if self.slow else 1)):
                if kwargs["stopping_criteria"](kwargs["input_ids"], None):
                    break
                kwargs["streamer"].put(torch.tensor([token]))
                time.sleep(0.005)
            kwargs["streamer"].end()
        finally:
            self.active -= 1
            self.finished.set()


class InferenceTests(unittest.TestCase):
    def test_streams_accumulated_text_and_explicit_generation_defaults(self):
        model = Model()
        runtime = InferenceRuntime(Tokenizer(), model)
        values = list(runtime.stream("hi", "Alex", []))
        self.assertEqual(values[-1], "Hello Alex friend ")
        self.assertTrue(model.finished.is_set())
        opts = model.kwargs[0]
        self.assertEqual(opts["max_new_tokens"], 256)
        self.assertEqual(opts["temperature"], 0.75)
        self.assertEqual(opts["top_p"], 0.9)
        self.assertEqual(opts["repetition_penalty"], 1.05)
        self.assertNotIn("past_key_values", opts)

    def test_generator_close_stops_and_joins_native_worker(self):
        model = Model(slow=True)
        runtime = InferenceRuntime(Tokenizer(), model)
        stream = runtime.stream("hi", "Alex", [])
        next(stream)
        stream.close()
        self.assertTrue(model.finished.is_set())
        self.assertEqual(model.active, 0)
        self.assertFalse(runtime.busy)

    def test_worker_exception_propagates_and_does_not_strand_slot(self):
        model = Model(fail=True)
        runtime = InferenceRuntime(Tokenizer(), model)
        with self.assertRaisesRegex(RuntimeError, "native generation failed"):
            list(runtime.stream("hi", "Alex", []))
        self.assertTrue(model.finished.is_set())
        self.assertFalse(runtime.busy)
        model.fail = False
        self.assertTrue(list(runtime.stream("retry", "Alex", []))[-1])

    def test_concurrent_calls_do_not_share_generation_state(self):
        model = Model()
        runtime = InferenceRuntime(Tokenizer(), model)
        errors = []
        def consume():
            try:
                list(runtime.stream("hi", "A", []))
            except Exception as error:
                errors.append(error)
        workers = [threading.Thread(target=consume) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=5)
        self.assertFalse(errors)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertEqual(model.peak_active, 1)
        self.assertIsNot(model.kwargs[0]["stopping_criteria"], model.kwargs[1]["stopping_criteria"])

    def test_snapshot_allowlist_excludes_adapter_files(self):
        self.assertIn("model-*.safetensors", MERGED_FILES)
        self.assertFalse(any("adapter" in pattern for pattern in MERGED_FILES))

    def test_deadline_stops_native_worker_and_releases_slot(self):
        model = Model(slow=True)
        runtime = InferenceRuntime(Tokenizer(), model)
        with patch("inference.GENERATION_SECONDS", 0.02):
            with self.assertRaisesRegex(TimeoutError, "time limit"):
                list(runtime.stream("hi", "Alex", []))
        self.assertTrue(model.finished.is_set())
        self.assertFalse(runtime.busy)


if __name__ == "__main__":
    unittest.main()
