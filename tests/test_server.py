import asyncio
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server import create_app


class ServerTests(unittest.TestCase):
    def test_http_logs_do_not_record_allocation_credentials(self):
        import logging

        from server import configure_logging
        configure_logging()
        for name in ("httpx", "httpx2", "httpcore", "httpcore2"):
            self.assertGreaterEqual(logging.getLogger(name).getEffectiveLevel(), logging.WARNING)

    def test_gradio_publishes_one_string_output_for_streamed_replies(self):
        from gradio.utils import get_return_types
        function, _ = create_app()._deferred_apis[0]
        self.assertEqual(get_return_types(function), [str])

    def test_shared_concurrency_group_on_gradio_endpoints(self):
        app = create_app()
        self.assertGreaterEqual(len(app._deferred_apis), 2)
        _, chat_opts = app._deferred_apis[0]
        _, img_opts = app._deferred_apis[1]

        self.assertEqual(chat_opts["api_name"], "chat")
        self.assertEqual(chat_opts["concurrency_limit"], 1)
        self.assertEqual(chat_opts["concurrency_id"], "gpu_execution")

        self.assertEqual(img_opts["api_name"], "generate_image")
        self.assertEqual(img_opts["concurrency_limit"], 1)
        self.assertEqual(img_opts["concurrency_id"], "gpu_execution")

    def test_only_frontend_assets_are_served(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertIn("/static/app.js", client.get("/").text)
            self.assertEqual(client.get("/static/styles.css").status_code, 200)
            for path in ["/server.py", "/requirements.txt", "/.git/config", "/.env",
                         "/static/../server.py", "/static/%2e%2e/server.py"]:
                with self.subTest(path=path):
                    self.assertEqual(client.get(path).status_code, 404)

    def test_health_reports_loaded_weights_without_claiming_a_gpu(self):
        with TestClient(create_app()) as client:
            self.assertFalse(client.get("/health").json()["model_loaded"])
        with TestClient(create_app(engine=object())) as client:
            health = client.get("/health").json()
            self.assertEqual(health["status"], "ready")
            self.assertEqual(health["gpu_allocation"], "on_demand")
            self.assertEqual(health["max_context_tokens"], 4096)

    def test_async_api_close_waits_for_underlying_generator_cleanup(self):
        closed = []
        def runner(message, user_name, history):
            try:
                yield "Hello"
                yield "Hello friend"
            finally:
                closed.append(True)
        app = create_app(runner=runner)
        function, options = app._deferred_apis[0]
        self.assertEqual(options["api_name"], "chat")
        self.assertEqual(options["concurrency_limit"], 1)
        async def check():
            stream = function("hi", "Alex", [])
            self.assertEqual(await anext(stream), "Hello")
            await stream.aclose()
            self.assertEqual(closed, [True])
        asyncio.run(check())

    def test_task_cancellation_waits_for_inflight_next_before_closing(self):
        entered = threading.Event()
        closed = threading.Event()
        def runner(message, user_name, history):
            try:
                entered.set()
                time.sleep(0.15)
                yield "first token"
            finally:
                closed.set()
        function, _ = create_app(runner=runner)._deferred_apis[0]
        async def check():
            stream = function("hi", "Alex", [])
            pending = asyncio.create_task(anext(stream))
            while not entered.is_set():
                await asyncio.sleep(0.001)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            self.assertTrue(closed.is_set())
            await stream.aclose()
        asyncio.run(check())

    def test_image_config_and_generation_endpoints(self):
        class MockImageService:
            status = {"provider": "realistic_vision", "has_api_key": True, "fallback_enabled": True}

            def generate(self, scene="", user_name="", **kwargs):
                if scene == "fail":
                    raise RuntimeError("Downstream service failure")
                return {
                    "image_id": "img123",
                    "url": "/api/image/view/img123?session=sess_1",
                    "caption": f"Photo for {user_name}",
                    "provider": "realistic_vision",
                }

        app = create_app(image_service=MockImageService())
        with TestClient(app) as client:
            config_resp = client.get("/api/image/config")
            self.assertEqual(config_resp.status_code, 200)
            self.assertEqual(config_resp.json()["provider"], "realistic_vision")

            gen_resp = client.post("/api/image", json={"scene": "in cozy sweater", "user_name": "Alex", "session_id": "sess_1"})
            self.assertEqual(gen_resp.status_code, 200)
            self.assertIn("/api/image/view/img123", gen_resp.json()["url"])
            self.assertEqual(gen_resp.json()["caption"], "Photo for Alex")

            fail_resp = client.post("/api/image", json={"scene": "fail", "user_name": "Alex", "session_id": "sess_2"})
            self.assertEqual(fail_resp.status_code, 503)

    def test_image_intent_endpoint_and_followup(self):
        app = create_app()
        with TestClient(app) as client:
            # Standalone explicit request
            resp = client.post("/api/image/intent", json={"message": "selfie of you wearing a red saree", "history": []})
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["is_explicit"])
            self.assertIn("red saree", data["scene"].lower())
            self.assertFalse(data["is_followup"])

            # Follow-up request with history
            history = [
                {"role": "user", "content": "selfie of you wearing a red saree"},
                {"role": "assistant", "content": "Coming right up!"},
            ]
            resp_followup = client.post("/api/image/intent", json={"message": "where is the photo?", "history": history})
            self.assertEqual(resp_followup.status_code, 200)
            data_followup = resp_followup.json()
            self.assertTrue(data_followup["is_explicit"])
            self.assertTrue(data_followup["is_followup"])
            self.assertIn("red saree", data_followup["scene"].lower())

            # Standalone follow-up without history should NOT be explicit
            resp_none = client.post("/api/image/intent", json={"message": "where is the photo?", "history": []})
            self.assertEqual(resp_none.status_code, 200)
            self.assertFalse(resp_none.json()["is_explicit"])

    def test_chat_photo_ack_avoids_awkward_long_or_preposition_prefixes(self):
        app = create_app()
        chat_fn, _ = app._deferred_apis[0]

        async def _collect(msg: str) -> str:
            out = ""
            async for chunk in chat_fn(msg, "Umran", []):
                out = chunk
            return out

        long_reply = asyncio.run(
            _collect("I want a photo of you to walk slowly down a quiet candlelit marble staircase in a red gown")
        )
        self.assertEqual(long_reply, "I'd love to! Taking that photo for you right now... 📸✨")
        self.assertNotIn("in to ", long_reply)

        undress_reply = asyncio.run(_collect("photo of you in undress?"))
        self.assertEqual(undress_reply, "I'd love to! Taking that photo for you right now... 📸✨")

        store_reply = asyncio.run(_collect("Send me a selfie picture of yours on a store"))
        self.assertEqual(store_reply, "I'd love to! Taking that photo on a store for you right now... 📸✨")
        self.assertNotIn("yours", store_reply.lower())
        self.assertNotIn("in on a store", store_reply.lower())

        with TestClient(app) as client:
            intent_resp = client.post(
                "/api/image/intent",
                json={"message": "Send me a selfie picture of yours on a store", "history": []},
            )
            self.assertEqual(intent_resp.status_code, 200)
            intent_data = intent_resp.json()
            self.assertTrue(intent_data["is_explicit"])
            self.assertTrue(intent_data["is_selfie"])
            self.assertEqual(intent_data["scene"], "on a store")

    def test_session_scoped_private_image_view_authorization(self):
        # Create a temporary dummy image file
        tmp_dir = Path(__file__).resolve().parent.parent / ".cache" / "private_generated"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dummy_file = tmp_dir / "private_test_photo.webp"
        dummy_file.write_bytes(b"WEBP_BINARY_DATA")

        class MockPrivateImageService:
            status = {}
            def get_authorized_image(self, image_id, token):
                if image_id == "private_test_photo.webp" and token == "valid_secret_token_123":
                    return dummy_file, "ok"
                if image_id == "expired_photo.webp" and token == "valid_secret_token_123":
                    return None, "expired"
                return None, "unauthorized"

        app = create_app(image_service=MockPrivateImageService())
        with TestClient(app) as client:
            # Authorized request with valid capability token
            ok_resp = client.get("/api/image/view/private_test_photo.webp?token=valid_secret_token_123")
            self.assertEqual(ok_resp.status_code, 200)
            self.assertEqual(ok_resp.content, b"WEBP_BINARY_DATA")

            # Unauthorized request (forged/wrong token)
            forbidden_resp = client.get("/api/image/view/private_test_photo.webp?token=forged_token_xyz")
            self.assertEqual(forbidden_resp.status_code, 403)

            # Missing token parameter
            missing_resp = client.get("/api/image/view/private_test_photo.webp")
            self.assertEqual(missing_resp.status_code, 403)

            # Expired image file (evicted by ephemeral storage)
            expired_resp = client.get("/api/image/view/expired_photo.webp?token=valid_secret_token_123")
            self.assertEqual(expired_resp.status_code, 404)

    def test_image_rate_limiting(self):
        class FastMockImageService:
            status = {}
            def generate(self, **kwargs):
                return {"url": "/mock.webp", "caption": "test"}

        app = create_app(image_service=FastMockImageService())
        with TestClient(app) as client:
            # First 5 calls in short burst succeed
            for i in range(5):
                resp = client.post("/api/image", json={"scene": "photo", "session_id": "rate_limited_session"})
                self.assertEqual(resp.status_code, 200, f"Call {i+1} failed")

            # 6th call within 60s should be rejected with 429 Too Many Requests
            resp6 = client.post("/api/image", json={"scene": "photo", "session_id": "rate_limited_session"})
            self.assertEqual(resp6.status_code, 429)

    def test_shared_gpu_gate_serializes_chat_and_image_generation(self):
        execution_order = []
        chat_entered = threading.Event()
        chat_release = threading.Event()

        def text_runner(message, user_name, history):
            execution_order.append("chat_start")
            chat_entered.set()
            chat_release.wait(timeout=2.0)
            execution_order.append("chat_end")
            yield "token"

        class MockSlowImageService:
            status = {}
            def generate(self, **kwargs):
                execution_order.append("image_start")
                execution_order.append("image_end")
                return {"url": "/mock.webp"}

        app = create_app(runner=text_runner, image_service=MockSlowImageService())
        chat_fn, _ = app._deferred_apis[0]

        async def run_concurrent():
            stream = chat_fn("hi", "Alex", [])
            stream_task = asyncio.create_task(anext(stream))

            while not chat_entered.is_set():
                await asyncio.sleep(0.005)

            with TestClient(app) as client:
                img_future = asyncio.to_thread(client.post, "/api/image", json={"scene": "photo", "session_id": "sess_serial"})
                await asyncio.sleep(0.05)
                self.assertNotIn("image_start", execution_order)

                chat_release.set()
                await stream_task
                await stream.aclose()

                resp = await img_future
                self.assertEqual(resp.status_code, 200)
                self.assertIn("image_start", execution_order)
                self.assertEqual(execution_order, ["chat_start", "chat_end", "image_start", "image_end"])

        asyncio.run(run_concurrent())

    def test_gradio_generate_image_endpoint_uses_shared_scheduler_without_deadlock(self):
        class MockSvc:
            status = {"provider": "moss"}

            def generate(self, scene="", user_name="", **kwargs):
                return {"image_id": "g1", "url": "/api/image/view/g1?token=t", "scene": scene, "caption": f"hi {user_name}"}

        app = create_app(image_service=MockSvc())
        img_fn, opts = app._deferred_apis[1]
        self.assertEqual(opts["api_name"], "generate_image")
        res = asyncio.run(
            img_fn(
                scene="dress",
                user_name="Umran",
                request_id="gradio-req-1",
                is_selfie=False,
                session_id="gradio-sess",
                original_user_instruction="I want to see your dress",
            )
        )
        self.assertEqual(res["url"], "/api/image/view/g1?token=t")
        self.assertEqual(res["caption"], "hi Umran")

    def test_zerogpu_image_decorator_and_default_provider(self):
        import ast
        import inspect

        import server

        src = Path(server.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        target_fn = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "generate_image_on_gpu":
                target_fn = node
                break
        self.assertIsNotNone(target_fn)
        gpu_decs = [
            d for d in target_fn.decorator_list
            if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "GPU"
        ]
        self.assertEqual(len(gpu_decs), 1)
        kw = {k.arg: ast.literal_eval(k.value) for k in gpu_decs[0].keywords if k.arg}
        self.assertEqual(kw.get("size"), "large")
        self.assertGreaterEqual(kw.get("duration", 0), 90)

        sig = inspect.signature(server.generate_image_on_gpu)
        self.assertIsNone(sig.parameters["is_selfie"].default)
        self.assertIn('os.environ.get("IMAGE_PROVIDER", "moss")', src)
        legacy_name = "lust" + "ify"
        self.assertNotIn(legacy_name, src.lower())


if __name__ == "__main__":
    unittest.main()
