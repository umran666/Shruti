"""Empirical Adversarial Challenge Suite - ZeroGPU Compatibility, Parameter Registration & Concurrency Serialization.

Requirement: R2 (ZeroGPU Compatibility, Parameter Registration, Concurrency Serialization, Capability Tokens)
Author: challenger_v3_m1_2
"""

import ast
import asyncio
import secrets
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient

import server
from image_backend import ImageRuntime, MockImageProvider


class TestZeroGPUImportOrder(unittest.TestCase):
    """Stress-test ZeroGPU import order to ensure dynamic CUDA emulation."""

    def _extract_first_import(self, file_path: Path) -> tuple[str, int]:
        """Extract the module name and line number of the first import in an AST."""
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        imports: list[tuple[int, int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for idx, alias in enumerate(node.names):
                    imports.append((node.lineno, node.col_offset + idx, alias.name))
            elif isinstance(node, ast.ImportFrom):
                imports.append((node.lineno, node.col_offset, node.module or ""))
        if not imports:
            return "", -1
        lineno, _, mod_name = min(imports)
        return mod_name, lineno

    def _check_no_heavy_imports_before_spaces(self, file_path: Path):
        """Verify that no torch, transformers, diffusers, or backend imports precede spaces."""
        heavy_modules = {"torch", "diffusers", "transformers", "accelerate", "inference", "chat_core"}
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        spaces_seen = False
        spaces_line = 999999

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "spaces":
                        spaces_seen = True
                        spaces_line = min(spaces_line, node.lineno)
            elif isinstance(node, ast.Try):
                # Check for try ... import spaces
                for body_item in node.body:
                    if isinstance(body_item, ast.Import):
                        for alias in body_item.names:
                            if alias.name == "spaces":
                                spaces_seen = True
                                spaces_line = min(spaces_line, body_item.lineno)

        self.assertTrue(spaces_seen, f"{file_path.name} does not import spaces")

        # Now check that no heavy import has a line number strictly less than spaces_line
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    if root_pkg in heavy_modules:
                        self.assertGreater(
                            node.lineno,
                            spaces_line,
                            f"Heavy module '{alias.name}' imported at line {node.lineno} before 'spaces' at line {spaces_line} in {file_path.name}",
                        )
            elif isinstance(node, ast.ImportFrom):
                root_pkg = (node.module or "").split(".")[0]
                if root_pkg in heavy_modules:
                    self.assertGreater(
                        node.lineno,
                        spaces_line,
                        f"Heavy module '{node.module}' imported at line {node.lineno} before 'spaces' at line {spaces_line} in {file_path.name}",
                    )

    def test_server_py_spaces_import_first(self):
        """Verify server.py imports spaces before any other module."""
        server_path = Path(server.__file__).resolve()
        first_mod, lineno = self._extract_first_import(server_path)
        self.assertEqual(first_mod, "spaces", f"First import in server.py must be spaces, found {first_mod}")
        self._check_no_heavy_imports_before_spaces(server_path)

    def test_image_backend_py_spaces_import_first(self):
        """Verify image_backend.py imports spaces before any ML modules."""
        import image_backend
        backend_path = Path(image_backend.__file__).resolve()
        self._check_no_heavy_imports_before_spaces(backend_path)

    def test_spaces_gpu_decorator_is_callable(self):
        """Verify @spaces.GPU decorator safely wraps async and sync functions."""
        import spaces

        @spaces.GPU
        def sync_worker(val: int) -> int:
            return val * 10

        self.assertEqual(sync_worker(5), 50)


class TestGGUFParameterRegistration(unittest.TestCase):
    """Stress-test pure-PyTorch GGUFParameter inheritance and module registration."""

    def setUp(self):
        from diffusers.quantizers.gguf.utils import GGML_QUANT_SIZES, GGUFParameter
        self.GGUFParameter = GGUFParameter
        self.GGML_QUANT_SIZES = GGML_QUANT_SIZES

    def test_parameter_inheritance_hierarchy(self):
        """Assert GGUFParameter strictly inherits from torch.nn.Parameter and torch.Tensor."""
        self.assertTrue(issubclass(self.GGUFParameter, torch.nn.Parameter))
        self.assertTrue(issubclass(self.GGUFParameter, torch.Tensor))

    def test_named_parameters_registration_across_quant_types(self):
        """Verify GGUFParameter is tracked by nn.Module.named_parameters() across diverse quant types."""
        available_types = list(self.GGML_QUANT_SIZES.keys())
        self.assertGreater(len(available_types), 0, "GGML_QUANT_SIZES must contain quantization formats")

        class QuantizedTransformerBlock(torch.nn.Module):
            def __init__(self, gguf_cls, q_types):
                super().__init__()
                self.submodule = torch.nn.Module()
                for i, q_type in enumerate(q_types[:4]):
                    # Allocate mock quantized raw byte buffer (32 bytes aligned)
                    raw_data = torch.randint(0, 255, (32,), dtype=torch.uint8)
                    param = gguf_cls(raw_data, requires_grad=False, quant_type=q_type)
                    if i % 2 == 0:
                        setattr(self, f"weight_layer_{i}", param)
                    else:
                        setattr(self.submodule, f"sub_weight_{i}", param)

        block = QuantizedTransformerBlock(self.GGUFParameter, available_types)
        param_names = [name for name, _ in block.named_parameters()]
        expected_params = [
            "weight_layer_0",
            "weight_layer_2",
            "submodule.sub_weight_1",
            "submodule.sub_weight_3",
        ]
        for exp in expected_params:
            self.assertIn(exp, param_names, f"Expected parameter {exp} not registered in named_parameters()")

        # Verify all retrieved objects are instances of torch.nn.Parameter and GGUFParameter
        for name, param in block.named_parameters():
            self.assertIsInstance(param, torch.nn.Parameter)
            self.assertIsInstance(param, self.GGUFParameter)
            self.assertFalse(param.requires_grad)

    def test_state_dict_and_cpu_device_movement(self):
        """Verify state_dict serialization and device movement on GGUFParameter."""
        q_type = list(self.GGML_QUANT_SIZES.keys())[0]
        raw_data = torch.randint(0, 255, (64,), dtype=torch.uint8)
        p = self.GGUFParameter(raw_data, quant_type=q_type)

        model = torch.nn.Module()
        model.q_weight = p
        state = model.state_dict()
        self.assertIn("q_weight", state)
        self.assertEqual(state["q_weight"].shape, raw_data.shape)

        # Move to CPU explicitly
        model.to("cpu")
        self.assertEqual(model.q_weight.device.type, "cpu")


class TestConcurrencySerialization(unittest.IsolatedAsyncioTestCase):
    """Stress-test gpu_gate = asyncio.Lock() serialization under heavy asynchronous load."""

    async def test_gpu_gate_serializes_concurrent_async_tasks(self):
        """Launch 20 concurrent tasks competing for gpu_gate; ensure max concurrency is strictly 1."""
        gpu_gate = asyncio.Lock()
        active_workers = 0
        max_active_workers = 0
        execution_trace = []
        num_tasks = 20

        async def simulated_gpu_worker(task_id: int):
            nonlocal active_workers, max_active_workers
            async with gpu_gate:
                active_workers += 1
                if active_workers > max_active_workers:
                    max_active_workers = active_workers
                execution_trace.append((task_id, "start", time.perf_counter()))
                # Simulate non-zero GPU execution time
                await asyncio.sleep(0.01)
                execution_trace.append((task_id, "end", time.perf_counter()))
                active_workers -= 1

        tasks = [asyncio.create_task(simulated_gpu_worker(i)) for i in range(num_tasks)]
        await asyncio.gather(*tasks)

        self.assertEqual(
            max_active_workers, 1,
            f"Adversarial concurrency failure: observed {max_active_workers} simultaneous workers inside gpu_gate!",
        )
        self.assertEqual(active_workers, 0)
        self.assertFalse(gpu_gate.locked())

        # Verify that each task's start came after the previous task's end
        for i in range(len(execution_trace) - 1):
            curr_action = execution_trace[i][1]
            next_action = execution_trace[i + 1][1]
            if curr_action == "start":
                self.assertEqual(
                    next_action, "end",
                    f"Overlapping execution detected at index {i}: {execution_trace[i]} followed by {execution_trace[i + 1]}",
                )

    async def test_gpu_gate_released_on_worker_cancellation(self):
        """Verify that when an in-flight GPU task is cancelled or fails, gpu_gate is released cleanly."""
        gpu_gate = asyncio.Lock()
        task_started = asyncio.Event()

        async def worker_to_cancel():
            async with gpu_gate:
                task_started.set()
                await asyncio.sleep(1.0)

        task = asyncio.create_task(worker_to_cancel())
        await task_started.wait()
        self.assertTrue(gpu_gate.locked())

        # Cancel the task while holding the lock
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        # Assert gpu_gate is released and immediately available for another worker
        self.assertFalse(gpu_gate.locked(), "gpu_gate remained locked after task cancellation!")

        acquired = False
        async with gpu_gate:
            acquired = True
        self.assertTrue(acquired)


class TestCapabilityTokenAuthorization(unittest.TestCase):
    """Stress-test capability-token authorization on /api/image/view/{image_id}."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="shruti_auth_test_")
        self.cache_dir = Path(self.tmp_dir) / ".cache"
        self.storage_dir = self.cache_dir / "private_generated"
        self.registry_file = self.cache_dir / "image_registry.json"
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.patchers = [
            patch("image_backend.PRIVATE_GENERATED_DIR", self.storage_dir),
            patch("image_backend.GENERATED_DIR", self.storage_dir),
            patch("image_backend.REGISTRY_FILE", self.registry_file),
        ]
        for p in self.patchers:
            p.start()

        self.provider = MockImageProvider()
        self.runtime = ImageRuntime(provider=self.provider, is_mock=True)

        mock_image_service = MagicMock()
        mock_image_service.status = {"provider": "mock", "available": True}
        mock_image_service.get_authorized_image = self.runtime.get_authorized_image
        mock_image_service.get_request_status = self.runtime.get_request_status
        mock_image_service.generate = self.runtime.generate

        self.app = server.create_app(
            runner=lambda *args, **kwargs: iter(["reply"]),
            image_runner=None,
            image_service=mock_image_service,
        )
        self.client = TestClient(self.app)

        # Generate a legitimate test image
        self.gen_res = self.runtime.generate(scene="beach sunset", user_name="Tester", session_id="test_sess_1")
        self.image_id = self.gen_res["image_id"]
        self.valid_token = self.gen_res["token"]
        self.assertTrue(self.image_id)
        self.assertTrue(self.valid_token)

    def tearDown(self):
        for p in reversed(self.patchers):
            p.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_authorized_access_with_valid_token(self):
        """Authorized request with exact capability token returns 200 OK and private Cache-Control."""
        resp = self.client.get(f"/api/image/view/{self.image_id}?token={self.valid_token}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("Cache-Control"), "private, no-cache")
        self.assertEqual(resp.headers.get("content-type"), "image/webp")
        self.assertGreater(len(resp.content), 0)

    def test_missing_token_strictly_returns_403(self):
        """Request without capability token returns 403 Forbidden."""
        resp = self.client.get(f"/api/image/view/{self.image_id}")
        self.assertEqual(resp.status_code, 403)
        self.assertIn("requires a valid capability token", resp.json().get("detail", ""))

    def test_empty_token_query_param_strictly_returns_403(self):
        """Request with empty token query parameter returns 403 Forbidden."""
        resp = self.client.get(f"/api/image/view/{self.image_id}?token=")
        self.assertEqual(resp.status_code, 403)

    def test_forged_invalid_token_strictly_returns_403(self):
        """Request with invalid/forged token returns 403 Forbidden."""
        forged_token = secrets.token_urlsafe(32)
        resp = self.client.get(f"/api/image/view/{self.image_id}?token={forged_token}")
        self.assertEqual(resp.status_code, 403)

    def test_tampered_token_single_char_flip_returns_403(self):
        """Flipping a single character in the valid capability token returns 403 Forbidden."""
        tampered_token = ("A" if self.valid_token[0] != "A" else "B") + self.valid_token[1:]
        resp = self.client.get(f"/api/image/view/{self.image_id}?token={tampered_token}")
        self.assertEqual(resp.status_code, 403)

    def test_nonexistent_image_id_returns_403(self):
        """Request for unknown image ID with random token returns 403 Forbidden."""
        resp = self.client.get(f"/api/image/view/nonexistent_id_99999?token={self.valid_token}")
        self.assertEqual(resp.status_code, 403)

    def test_expired_image_with_valid_token_returns_404(self):
        """When an authorized image file is removed by storage TTL cleanup, returns 404."""
        # Delete the backing physical file from storage while leaving metadata in registry
        file_path = self.storage_dir / f"{self.image_id}.webp"
        self.assertTrue(file_path.is_file())
        file_path.unlink()

        resp = self.client.get(f"/api/image/view/{self.image_id}?token={self.valid_token}")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("expired or was removed", resp.json().get("detail", ""))

    def test_session_token_fallback(self):
        """Verify session parameter can supply capability token if token parameter is omitted."""
        resp = self.client.get(f"/api/image/view/{self.image_id}?session={self.valid_token}")
        self.assertEqual(resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
