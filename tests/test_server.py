import asyncio
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr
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
        self.assertEqual(store_reply, "I'd love to! Taking that photo in a retail store for you right now... 📸✨")
        self.assertNotIn("yours", store_reply.lower())
        self.assertNotIn("in on a store", store_reply.lower())
        self.assertNotIn("in in a", store_reply.lower())

        imagine_store_reply = asyncio.run(_collect("/imagine retail store"))
        self.assertEqual(imagine_store_reply, "I'd love to! Taking that photo in a retail store for you right now... 📸✨")
        self.assertNotIn("in retail store", imagine_store_reply.lower())

        autumn_reply = asyncio.run(_collect("/imagine autumn leaves"))
        self.assertEqual(autumn_reply, "I'd love to! Taking that photo among autumn leaves for you right now... 📸✨")
        self.assertNotIn("in among", autumn_reply.lower())

        poolside_reply = asyncio.run(_collect("/imagine poolside"))
        self.assertEqual(poolside_reply, "I'd love to! Taking that photo by the poolside for you right now... 📸✨")

        rain_reply = asyncio.run(_collect("send a picture of yourself standing in rain"))
        self.assertEqual(rain_reply, "I'd love to! Taking that photo standing in rain for you right now... 📸✨")
        self.assertNotIn("in standing", rain_reply.lower())

    def test_chat_photo_ack_doing_yoga_and_preposition_prefixes(self):
        app = create_app()
        chat_fn, _ = app._deferred_apis[0]

        async def _collect(msg: str) -> str:
            out = ""
            async for chunk in chat_fn(msg, "Umran", []):
                out = chunk
            return out

        yoga_reply = asyncio.run(_collect("Send me a photo of you doing yoga"))
        self.assertEqual(yoga_reply, "I'd love to! Taking that photo doing yoga for you right now... 📸✨")
        self.assertNotIn("in doing", yoga_reply.lower())

        for scene_phrase in (
            "behind the counter",
            "around town",
            "through the forest",
            "across the street",
            "between the trees",
            "over the bridge",
        ):
            with self.subTest(scene=scene_phrase):
                reply = asyncio.run(_collect(f"/imagine {scene_phrase}"))
                self.assertEqual(
                    reply,
                    f"I'd love to! Taking that photo {scene_phrase} for you right now... 📸✨",
                )
                self.assertNotIn(f"in {scene_phrase}", reply.lower())

        from chat_core import ImageIntent, IntentResult
        from server import _format_photo_ack

        for raw_scene, expected_fragment in (
            ("on a store", "in a retail store"),
            ("retail store", "in a retail store"),
            ("in retail store", "in a retail store"),
            ("autumn leaves", "among autumn leaves"),
            ("poolside", "by the poolside"),
        ):
            fallback_ack = _format_photo_ack(
                IntentResult(ImageIntent.EXPLICIT_SCENE, raw_scene, True, is_selfie=False),
                scene_emoji="📸💕",
                selfie_ack="I'd love to! Taking a sweet selfie for you right now... ✨",
                generic_ack="I'd love to! Snapping a photo for you right now... 📸💕",
            )
            self.assertIn(expected_fragment, fallback_ack)
            self.assertNotIn("in in a", fallback_ack.lower())
            self.assertNotIn("in on a", fallback_ack.lower())
            self.assertNotIn("in retail store", fallback_ack.lower())

        with TestClient(app) as client:
            intent_resp = client.post(
                "/api/image/intent",
                json={"message": "Send me a selfie picture of yours on a store", "history": []},
            )
            self.assertEqual(intent_resp.status_code, 200)
            intent_data = intent_resp.json()
            self.assertTrue(intent_data["is_explicit"])
            self.assertTrue(intent_data["is_selfie"])
            self.assertEqual(intent_data["scene"], "in a retail store")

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

    def test_dual_window_rate_limit_blocks_rotated_sessions_and_gradio_endpoint(self):
        class FastMockImageService:
            status = {"provider": "moss"}

            def generate(self, scene="", user_name="", request_id="", **kwargs):
                return {
                    "image_id": request_id or "m1",
                    "url": f"/api/image/view/{request_id or 'm1'}?token=tok",
                    "caption": f"ok {user_name}",
                }

        app = create_app(image_service=FastMockImageService())
        img_fn, opts = app._deferred_apis[1]
        self.assertEqual(opts["api_name"], "generate_image")

        with TestClient(app) as client:
            # 6 distinct sessions across HTTP /api/image from rightmost XFF 9.9.9.9
            for i in range(6):
                resp = client.post(
                    "/api/image",
                    headers={"X-Forwarded-For": "1.2.3.4, 9.9.9.9"},
                    json={"scene": f"s{i}", "session_id": f"rot_http_{i}", "request_id": f"r_http_{i}"},
                )
                self.assertEqual(resp.status_code, 200, f"HTTP call {i+1} failed: {resp.text}")

            # 6 more distinct sessions across Gradio @app.api(name="generate_image") from same rightmost IP 9.9.9.9
            for i in range(6):
                gr_req = gr.Request(
                    headers={"X-Forwarded-For": "5.6.7.8, 9.9.9.9"},
                    client={"host": "127.0.0.1"},
                )
                res = asyncio.run(
                    img_fn(
                        scene=f"g{i}",
                        user_name="Alex",
                        request_id=f"r_gr_{i}",
                        session_id=f"rot_gr_{i}",
                        request=gr_req,
                    )
                )
                self.assertIn("url", res)

            # 13th call with brand-new session_id from 9.9.9.9 must be blocked on HTTP (429) and Gradio (gr.Error)
            resp13 = client.post(
                "/api/image",
                headers={"X-Forwarded-For": "11.22.33.44, 9.9.9.9"},
                json={"scene": "blocked", "session_id": "rot_new_http", "request_id": "r_http_13"},
            )
            self.assertEqual(resp13.status_code, 429)

            gr_req13 = gr.Request(
                headers={"X-Forwarded-For": "11.22.33.44, 9.9.9.9"},
                client={"host": "127.0.0.1"},
            )
            with self.assertRaises(gr.Error):
                asyncio.run(
                    img_fn(
                        scene="blocked",
                        user_name="Alex",
                        request_id="r_gr_13",
                        session_id="rot_new_gr",
                        request=gr_req13,
                    )
                )

            # Spoofed leftmost 9.9.9.9 with fresh rightmost 8.8.8.8 must NOT be blocked
            resp_other_ip = client.post(
                "/api/image",
                headers={"X-Forwarded-For": "9.9.9.9, 8.8.8.8"},
                json={"scene": "allowed", "session_id": "rot_other_ip", "request_id": "r_other_1"},
            )
            self.assertEqual(resp_other_ip.status_code, 200)

            # Per-session window (5) on Gradio endpoint from dedicated IP 7.7.7.7
            for i in range(5):
                gr_req_s = gr.Request(headers={"X-Forwarded-For": "7.7.7.7"}, client={"host": "127.0.0.1"})
                res_s = asyncio.run(
                    img_fn(scene="s", user_name="Alex", request_id=f"gr_s_{i}", session_id="gr_sess_cap", request=gr_req_s)
                )
                self.assertIn("url", res_s)
            with self.assertRaises(gr.Error):
                gr_req_s6 = gr.Request(headers={"X-Forwarded-For": "7.7.7.7"}, client={"host": "127.0.0.1"})
                asyncio.run(
                    img_fn(scene="s", user_name="Alex", request_id="gr_s_6", session_id="gr_sess_cap", request=gr_req_s6)
                )

        # Verify stale rate-limit keys are pruned when window expires and map sizes stay <= 4096
        with patch.dict(os.environ, {"SHRUTI_RATE_LIMIT_WINDOW": "0.05"}):
            app_prune = create_app(image_service=FastMockImageService())
            prune_fn, _ = app_prune._deferred_apis[1]

            async def _exercise_prune():
                for i in range(5):
                    await prune_fn(
                        scene="p",
                        request_id=f"p_{i}",
                        session_id=f"ps_{i}",
                        request=gr.Request(headers={"X-Forwarded-For": f"10.0.0.{i+1}"}, client={"host": "127.0.0.1"}),
                    )
                await asyncio.sleep(0.08)
                await prune_fn(
                    scene="p_fresh",
                    request_id="p_fresh",
                    session_id="ps_fresh",
                    request=gr.Request(headers={"X-Forwarded-For": "10.0.0.99"}, client={"host": "127.0.0.1"}),
                )

            asyncio.run(_exercise_prune())
            session_map, ip_map = app_prune.state.rate_limit_maps
            self.assertEqual(len(session_map), 1)
            self.assertEqual(len(ip_map), 1)

        with patch.dict(os.environ, {"SHRUTI_RATE_LIMIT_WINDOW": "60"}):
            app_cap = create_app(image_service=FastMockImageService())
            cap_fn, _ = app_cap._deferred_apis[1]

            async def _fill_4105():
                for i in range(4105):
                    ip = f"10.{(i // 65536) % 256}.{(i // 256) % 256}.{i % 256}"
                    await cap_fn(
                        scene="cap",
                        request_id=f"cap_{i}",
                        session_id=f"caps_{i}",
                        request=gr.Request(headers={"X-Forwarded-For": ip}, client={"host": "127.0.0.1"}),
                    )

            asyncio.run(_fill_4105())
            session_map_cap, ip_map_cap = app_cap.state.rate_limit_maps
            self.assertLessEqual(len(session_map_cap), 4096)
            self.assertLessEqual(len(ip_map_cap), 4096)

    def test_origin_and_cancel_token_guards_and_status_does_not_leak_token(self):
        gates = {
            "req_hold_1": threading.Event(),
            "req_c2": threading.Event(),
            "req_c3": threading.Event(),
        }
        entered = {
            "req_hold_1": threading.Event(),
            "req_c2": threading.Event(),
            "req_c3": threading.Event(),
        }

        class ControllableImageService:
            status = {"provider": "moss"}

            def generate(self, scene="", user_name="", request_id="", **kwargs):
                if scene == "hold":
                    ev = entered.get(request_id)
                    if ev is not None:
                        ev.set()
                    gates.get(request_id, gates["req_hold_1"]).wait(timeout=2.0)
                return {
                    "image_id": request_id or "img_ok",
                    "url": f"/api/image/view/{request_id or 'img_ok'}?token=cap_tok",
                    "caption": "ok",
                }

        app = create_app(image_service=ControllableImageService())
        with TestClient(app) as client:
            # Cross-site Origin / Referer and untrusted Origin: null rejected with 403
            r_evil = client.post(
                "/api/image",
                headers={"Origin": "https://evil.example", "X-Forwarded-For": "20.0.0.1"},
                json={"scene": "a", "session_id": "s1"},
            )
            self.assertEqual(r_evil.status_code, 403)

            r_ref = client.post(
                "/api/image",
                headers={"Referer": "https://evil.example/attack.html", "X-Forwarded-For": "20.0.0.2"},
                json={"scene": "a", "session_id": "s1"},
            )
            self.assertEqual(r_ref.status_code, 403)

            r_null_cross = client.post(
                "/api/image",
                headers={"Origin": "null", "Sec-Fetch-Site": "cross-site", "X-Forwarded-For": "20.0.0.3"},
                json={"scene": "a", "session_id": "s1"},
            )
            self.assertEqual(r_null_cross.status_code, 403)

            r_null_missing = client.post(
                "/api/image",
                headers={"Origin": "null", "X-Forwarded-For": "20.0.0.4"},
                json={"scene": "a", "session_id": "s1"},
            )
            self.assertEqual(r_null_missing.status_code, 403)

            # Origin: null allowed with Sec-Fetch-Site: same-origin or same-site
            r_null_same = client.post(
                "/api/image",
                headers={"Origin": "null", "Sec-Fetch-Site": "same-origin", "X-Forwarded-For": "20.0.0.5"},
                json={"scene": "a", "session_id": "s1", "request_id": "req_null_same"},
            )
            self.assertEqual(r_null_same.status_code, 200)
            self.assertTrue(r_null_same.json().get("cancel_token"))

            r_null_site = client.post(
                "/api/image",
                headers={"Origin": "null", "Sec-Fetch-Site": "same-site", "X-Forwarded-For": "20.0.0.6"},
                json={"scene": "a", "session_id": "s2", "request_id": "req_null_site"},
            )
            self.assertEqual(r_null_site.status_code, 200)

            # Same-origin with default ports, testserver, localhost, 127.0.0.1, and X-Forwarded-Proto
            for idx, hdrs in enumerate([
                {"Origin": "http://testserver", "X-Forwarded-For": "20.0.1.1"},
                {"Origin": "http://testserver:80", "X-Forwarded-For": "20.0.2.2"},
                {"Host": "localhost:7860", "Origin": "http://localhost:7860", "X-Forwarded-For": "20.0.3.3"},
                {"Host": "127.0.0.1:7860", "Origin": "http://127.0.0.1:7860", "X-Forwarded-For": "20.0.4.4"},
                {
                    "Host": "umranz-shruti-soft-chat.hf.space",
                    "X-Forwarded-Proto": "https",
                    "Origin": "https://umranz-shruti-soft-chat.hf.space",
                    "X-Forwarded-For": "20.0.5.5",
                },
            ]):
                ok_r = client.post("/api/image", headers=hdrs, json={"scene": "ok", "session_id": f"orig_{idx}", "request_id": f"orig_req_{idx}"})
                self.assertEqual(ok_r.status_code, 200, f"Header combo {hdrs} failed: {ok_r.text}")

            # Status endpoint must never leak cancel_token
            st_completed = client.get("/api/image/status/req_null_same")
            self.assertEqual(st_completed.status_code, 200)
            self.assertNotIn("cancel_token", st_completed.json())

            # Async queued job: test status non-leak, origin check on cancel, missing/wrong token 403, valid token 200
            try:
                q_resp = client.post(
                    "/api/image",
                    headers={"X-Forwarded-For": "20.0.6.1"},
                    json={"scene": "hold", "session_id": "s_cancel", "request_id": "req_hold_1", "wait": False},
                )
                self.assertEqual(q_resp.status_code, 200)
                q_data = q_resp.json()
                self.assertEqual(q_data["status"], "QUEUED")
                cancel_tok = q_data.get("cancel_token")
                self.assertTrue(cancel_tok)

                self.assertTrue(entered["req_hold_1"].wait(timeout=2.0))
                st_running = client.get("/api/image/status/req_hold_1")
                self.assertEqual(st_running.status_code, 200)
                self.assertEqual(st_running.json()["status"], "RUNNING")
                self.assertNotIn("cancel_token", st_running.json())

                # Cancel guards
                self.assertEqual(
                    client.post(
                        "/api/image/cancel/req_hold_1",
                        headers={"Origin": "https://evil.example", "X-Cancel-Token": cancel_tok},
                    ).status_code,
                    403,
                )
                self.assertEqual(client.post("/api/image/cancel/req_hold_1").status_code, 403)
                self.assertEqual(client.post("/api/image/cancel/req_hold_1?cancel_token=wrong_tok").status_code, 403)
                self.assertEqual(
                    client.post("/api/image/cancel/req_hold_1", headers={"X-Cancel-Token": "wrong_tok"}).status_code,
                    403,
                )
                self.assertEqual(
                    client.post("/api/image/cancel/req_hold_1", json={"cancel_token": "wrong_tok"}).status_code,
                    403,
                )

                # Valid cancel via X-Cancel-Token
                c_ok1 = client.post("/api/image/cancel/req_hold_1", headers={"X-Cancel-Token": cancel_tok})
                self.assertEqual(c_ok1.status_code, 200)
                self.assertEqual(c_ok1.json()["status"], "CANCELLED")
                gates["req_hold_1"].set()

                # Valid cancel via JSON body and query param
                q2 = client.post(
                    "/api/image",
                    headers={"X-Forwarded-For": "20.0.6.2"},
                    json={"scene": "hold", "session_id": "s_c2", "request_id": "req_c2", "wait": False},
                ).json()
                self.assertEqual(q2["status"], "QUEUED")
                self.assertTrue(entered["req_c2"].wait(timeout=2.0))
                c_ok2 = client.post("/api/image/cancel/req_c2", json={"cancel_token": q2["cancel_token"]})
                self.assertEqual(c_ok2.status_code, 200)
                self.assertEqual(c_ok2.json()["status"], "CANCELLED")
                gates["req_c2"].set()

                q3 = client.post(
                    "/api/image",
                    headers={"X-Forwarded-For": "20.0.6.3"},
                    json={"scene": "hold", "session_id": "s_c3", "request_id": "req_c3", "wait": False},
                ).json()
                self.assertEqual(q3["status"], "QUEUED")
                self.assertTrue(entered["req_c3"].wait(timeout=2.0))
                c_ok3 = client.post(f"/api/image/cancel/req_c3?cancel_token={q3['cancel_token']}")
                self.assertEqual(c_ok3.status_code, 200)
                self.assertEqual(c_ok3.json()["status"], "CANCELLED")
                gates["req_c3"].set()
            finally:
                for gate in gates.values():
                    gate.set()

    def test_cancel_file_isolated_by_session_id(self):
        import server
        from server import _cancel_flag_path, _FileCancelToken

        with tempfile.TemporaryDirectory() as tmpdir:
            priv_dir = Path(tmpdir)
            with patch.object(server, "PRIVATE_GENERATED_DIR", priv_dir):
                path_a = _cancel_flag_path("sessA", "req1")
                path_b = _cancel_flag_path("sessB", "req1")
                self.assertIsNotNone(path_a)
                self.assertIsNotNone(path_b)
                self.assertNotEqual(path_a, path_b)
                self.assertTrue(path_a.name.startswith(".cancel_"))
                self.assertEqual(len(path_a.name.removeprefix(".cancel_")), 64)
                self.assertIsNone(_cancel_flag_path("sessA", ""))

                path_a.touch()
                tok_a = _FileCancelToken(cancel_path=path_a)
                tok_b = _FileCancelToken(cancel_path=path_b)
                self.assertTrue(tok_a.is_set())
                self.assertFalse(tok_b.is_set())

    def test_canonical_dispatch_omits_cancel_token_on_zerogpu_and_uses_file_flag(self):
        import server
        from server import _cancel_flag_path

        # Ensure inspect.signature probing is gone from server.py
        server_src = Path(server.__file__).read_text(encoding="utf-8")
        self.assertNotIn("inspect.signature", server_src)

        captured_gpu_calls: list[dict] = []

        def fake_gpu_fn(**kwargs):
            captured_gpu_calls.append(dict(kwargs))
            return {"image_id": "gpu1", "url": "/api/image/view/gpu1?token=t", "caption": "ok"}

        # 1. _dispatch_image in SPACES_ZERO_GPU mode must call generate_image_on_gpu WITHOUT cancel_token
        with patch.dict(os.environ, {"SPACES_ZERO_GPU": "1"}, clear=False):
            with patch.object(server, "generate_image_on_gpu", side_effect=fake_gpu_fn):
                app = create_app()
                with TestClient(app) as client:
                    resp = client.post(
                        "/api/image",
                        json={"scene": "garden", "session_id": "sess_gpu", "request_id": "req_gpu"},
                    )
                    self.assertEqual(resp.status_code, 200)

        self.assertEqual(len(captured_gpu_calls), 1)
        self.assertNotIn("cancel_token", captured_gpu_calls[0])
        self.assertEqual(captured_gpu_calls[0]["session_id"], "sess_gpu")
        self.assertEqual(captured_gpu_calls[0]["request_id"], "req_gpu")

        # 2. Inside generate_image_on_gpu, _FileCancelToken isolates by (session_id, request_id)
        seen_tokens: list[tuple[str, bool]] = []

        class _FakeImageRuntime:
            def generate(self, **kwargs):
                tok = kwargs.get("cancel_token")
                seen_tokens.append((kwargs.get("session_id", ""), bool(tok and tok.is_set())))
                return {"image_id": "ok", "url": "/api/image/view/ok?token=t"}

        with tempfile.TemporaryDirectory() as tmpdir:
            priv_dir = Path(tmpdir)
            with (
                patch.object(server, "PRIVATE_GENERATED_DIR", priv_dir),
                patch.object(server, "image_runtime", _FakeImageRuntime()),
            ):
                flag_a = _cancel_flag_path("sessA", "req1")
                flag_a.touch()
                server.generate_image_on_gpu(
                    scene="beach", user_name="Alex", request_id="req1", is_selfie=True, session_id="sessA"
                )
                server.generate_image_on_gpu(
                    scene="beach", user_name="Alex", request_id="req1", is_selfie=True, session_id="sessB"
                )

        self.assertEqual(seen_tokens, [("sessA", True), ("sessB", False)])

        # 3. In-process image_runner receives cancel_token directly
        runner_calls: list[dict] = []

        def fake_runner(**kwargs):
            runner_calls.append(dict(kwargs))
            return {"image_id": "run1", "url": "/api/image/view/run1?token=t"}

        app_runner = create_app(image_runner=fake_runner)
        with TestClient(app_runner) as client:
            r_run = client.post("/api/image", json={"scene": "cafe", "session_id": "s_run", "request_id": "req_run"})
            self.assertEqual(r_run.status_code, 200)
        self.assertEqual(len(runner_calls), 1)
        self.assertIsNotNone(runner_calls[0].get("cancel_token"))
        self.assertTrue(hasattr(runner_calls[0]["cancel_token"], "is_set"))

    def test_mid_run_generation_cancelled_returns_200_cancelled_and_no_unretrieved_task_error(self):
        import gc

        import server
        from image_backend import CanonicalPhotoRequest, GenerationCancelled
        from server import SharedGPUScheduler, _cancel_flag_path

        class _CancellingImageService:
            status = {"provider": "moss"}

            def generate(self, scene="", user_name="", request_id="", **kwargs):
                raise GenerationCancelled("Diffusion generation cancelled")

        app = create_app(image_service=_CancellingImageService())
        img_fn, _ = app._deferred_apis[1]

        with TestClient(app) as client:
            with patch.object(server.LOGGER, "exception") as mock_log_exc:
                rest_resp = client.post(
                    "/api/image",
                    headers={"X-Forwarded-For": "30.0.0.1"},
                    json={"scene": "garden", "session_id": "s_gc", "request_id": "req_gc_rest"},
                )
            self.assertEqual(rest_resp.status_code, 200, rest_resp.text)
            self.assertEqual(rest_resp.json()["status"], "CANCELLED")
            self.assertEqual(rest_resp.json()["state"], "CANCELLED")
            mock_log_exc.assert_not_called()

            st_resp = client.get("/api/image/status/req_gc_rest")
            self.assertEqual(st_resp.status_code, 200)
            self.assertEqual(st_resp.json()["status"], "CANCELLED")
            self.assertIsNotNone(st_resp.json()["completed_at"])

        # Gradio api_generate_image must also return CANCELLED cleanly instead of gr.Error
        gr_res = asyncio.run(
            img_fn(
                scene="garden",
                user_name="Alex",
                request_id="req_gc_gradio",
                session_id="s_gc_gradio",
            )
        )
        self.assertEqual(gr_res["status"], "CANCELLED")

        # wait=False with mid-run GenerationCancelled AND file-only cancel flag trigger must not leak unretrieved exceptions
        async def _check_wait_false_and_file_only_cancel():
            loop = asyncio.get_running_loop()
            loop_errors: list[dict] = []
            prev_handler = loop.get_exception_handler()
            loop.set_exception_handler(lambda _lp, ctx: loop_errors.append(ctx))
            try:
                scheduler = SharedGPUScheduler()

                # Subcase 1: worker raises GenerationCancelled on wait=False without task.cancel()
                def _raise_gc(**kwargs):
                    raise GenerationCancelled("Diffusion generation cancelled")

                req1 = CanonicalPhotoRequest(request_id="req_wf_gc", session_id="s_wf_1", original_user_instruction="a")
                q1 = await scheduler.schedule_image_generation(req1, _raise_gc, wait=False)
                self.assertEqual(q1["status"], "QUEUED")
                task1 = scheduler._jobs["req_wf_gc"]["task"]
                res1 = await task1
                self.assertEqual(res1["status"], "CANCELLED")
                self.assertIsNone(task1.exception())

                # Subcase 2: worker returns normally after file-only .cancel_<sha256> flag was touched on disk
                entered = threading.Event()
                proceed = threading.Event()

                def _file_cancel_worker(request_id="", session_id="", **kwargs):
                    entered.set()
                    proceed.wait(timeout=2.0)
                    return {"image_id": request_id, "status": "COMPLETED"}

                req2 = CanonicalPhotoRequest(request_id="req_wf_file", session_id="s_wf_2", original_user_instruction="b")
                await scheduler.schedule_image_generation(req2, _file_cancel_worker, wait=False)
                while not entered.is_set():
                    await asyncio.sleep(0.005)
                flag2 = _cancel_flag_path("s_wf_2", "req_wf_file")
                flag2.parent.mkdir(parents=True, exist_ok=True)
                flag2.touch()
                proceed.set()

                task2 = scheduler._jobs["req_wf_file"]["task"]
                res2 = await task2
                self.assertEqual(res2["status"], "CANCELLED")
                self.assertFalse(flag2.exists())
                st2 = await scheduler.get_job_status("req_wf_file")
                self.assertEqual(st2["status"], "CANCELLED")

                # Subcase 3: worker raises generic RuntimeError on wait=False without caller awaiting task
                def _raise_fail(**kwargs):
                    raise RuntimeError("boom")

                req3 = CanonicalPhotoRequest(request_id="req_wf_fail", session_id="s_wf_3", original_user_instruction="c")
                await scheduler.schedule_image_generation(req3, _raise_fail, wait=False)
                task3 = scheduler._jobs["req_wf_fail"]["task"]
                while not task3.done():
                    await asyncio.sleep(0.005)
                del task3
                gc.collect()
                await asyncio.sleep(0.01)
                self.assertEqual(loop_errors, [])
            finally:
                loop.set_exception_handler(prev_handler)

        asyncio.run(_check_wait_false_and_file_only_cancel())

    def test_cancel_terminal_job_returns_409_and_403_on_bad_token_without_orphan_flag(self):
        import server
        from server import _cancel_flag_path

        class _DoneImageService:
            status = {"provider": "moss"}

            def generate(self, scene="", user_name="", request_id="", **kwargs):
                return {
                    "image_id": request_id or "done1",
                    "url": f"/api/image/view/{request_id or 'done1'}?token=cap",
                    "caption": "done",
                }

        with tempfile.TemporaryDirectory() as tmpdir:
            priv_dir = Path(tmpdir)
            with patch.object(server, "PRIVATE_GENERATED_DIR", priv_dir):
                app = create_app(image_service=_DoneImageService())
                with TestClient(app) as client:
                    done_resp = client.post(
                        "/api/image",
                        headers={"X-Forwarded-For": "30.0.1.1"},
                        json={"scene": "beach", "session_id": "sess_done", "request_id": "req_done"},
                    )
                    self.assertEqual(done_resp.status_code, 200)
                    done_data = done_resp.json()
                    self.assertEqual(done_data["status"], "COMPLETED")
                    cancel_tok = done_data["cancel_token"]

                    flag_path = _cancel_flag_path("sess_done", "req_done")
                    self.assertFalse(flag_path.exists())

                    # Missing/bad cancel token still returns 403 and creates no file
                    self.assertEqual(client.post("/api/image/cancel/req_done").status_code, 403)
                    self.assertEqual(
                        client.post("/api/image/cancel/req_done", headers={"X-Cancel-Token": "wrong"}).status_code,
                        403,
                    )
                    self.assertFalse(flag_path.exists())

                    # Valid token on COMPLETED job returns 409 without touching .cancel_<sha256>
                    c_term = client.post("/api/image/cancel/req_done", headers={"X-Cancel-Token": cancel_tok})
                    self.assertEqual(c_term.status_code, 409)
                    self.assertEqual(c_term.json()["status"], "COMPLETED")
                    self.assertEqual(c_term.json()["state"], "COMPLETED")
                    self.assertFalse(flag_path.exists())

                    st = client.get("/api/image/status/req_done")
                    self.assertEqual(st.status_code, 200)
                    self.assertEqual(st.json()["status"], "COMPLETED")

    def test_get_header_and_rate_limit_handle_gradio_request_with_items_and_get_headers(self):
        from starlette.datastructures import Headers

        from server import _get_header

        class _FastMockImageService:
            status = {"provider": "moss"}

            def generate(self, scene="", user_name="", request_id="", **kwargs):
                return {
                    "image_id": request_id or "hdr1",
                    "url": f"/api/image/view/{request_id or 'hdr1'}?token=tok",
                    "caption": "ok",
                }

        class _SlotsOnlyGetHeaders:
            __slots__ = ("_data",)

            def __init__(self, data: dict[str, str]):
                self._data = data

            def get(self, key: str, default=None):
                return self._data.get(key, default)

        class _FakeReq:
            def __init__(self, headers):
                self.headers = headers

        gr_req = gr.Request(
            headers={"items": "evil", "get": "evil", "x-forwarded-for": "1.2.3.4"},
            client={"host": "127.0.0.1"},
        )
        self.assertEqual(_get_header(gr_req, "x-forwarded-for"), "1.2.3.4")
        self.assertEqual(_get_header(gr_req, "items"), "evil")
        self.assertEqual(_get_header(gr_req, "get"), "evil")

        # Verify Mapping (Starlette Headers / dict) and __slots__-only fallback as well
        starlette_req = _FakeReq(Headers({"items": "evil", "get": "evil", "X-Forwarded-For": "2.3.4.5"}))
        self.assertEqual(_get_header(starlette_req, "x-forwarded-for"), "2.3.4.5")
        self.assertEqual(_get_header(starlette_req, "items"), "evil")
        self.assertEqual(_get_header(_FakeReq(_SlotsOnlyGetHeaders({"x-forwarded-for": "3.4.5.6"})), "x-forwarded-for"), "3.4.5.6")

        app = create_app(image_service=_FastMockImageService())
        img_fn, _ = app._deferred_apis[1]

        async def _exercise_gradio_rate_limit():
            for i in range(5):
                req_i = gr.Request(
                    headers={"items": "evil", "get": "evil", "x-forwarded-for": "1.2.3.4"},
                    client={"host": "127.0.0.1"},
                )
                res = await img_fn(
                    scene=f"s_{i}",
                    user_name="Alex",
                    request_id=f"hdr_ok_{i}",
                    session_id=f"hdr_sess_{i}",
                    request=req_i,
                )
                self.assertIn("url", res)

            # Different X-Forwarded-For IP with the same shadowed headers must remain unaffected by 1.2.3.4's bucket,
            # while 1.2.3.4 on the same session hits the 5/session cap cleanly (raising gr.Error, not TypeError).
            for i in range(5):
                req_same_sess = gr.Request(
                    headers={"items": "evil", "get": "evil", "x-forwarded-for": "9.8.7.6"},
                    client={"host": "127.0.0.1"},
                )
                await img_fn(
                    scene="same",
                    user_name="Alex",
                    request_id=f"hdr_s_{i}",
                    session_id="hdr_shared_sess",
                    request=req_same_sess,
                )

            with self.assertRaises(gr.Error):
                await img_fn(
                    scene="blocked",
                    user_name="Alex",
                    request_id="hdr_s_6",
                    session_id="hdr_shared_sess",
                    request=gr.Request(
                        headers={"items": "evil", "get": "evil", "x-forwarded-for": "9.8.7.6"},
                        client={"host": "127.0.0.1"},
                    ),
                )

            # Confirm 1.2.3.4's IP counter (5) wasn't bypassed by falling back to 127.0.0.1 when 9.8.7.6 ran 6 times
            ok_1234 = await img_fn(
                scene="still_under_ip_cap",
                user_name="Alex",
                request_id="hdr_ok_6",
                session_id="hdr_sess_6",
                request=gr.Request(
                    headers={"items": "evil", "get": "evil", "x-forwarded-for": "1.2.3.4"},
                    client={"host": "127.0.0.1"},
                ),
            )
            self.assertIn("url", ok_1234)

        asyncio.run(_exercise_gradio_rate_limit())

    def test_get_header_custom_dict_items_and_get_objects(self):
        from types import SimpleNamespace

        from server import _get_header

        class _FakeReq:
            def __init__(self, headers):
                self.headers = headers

        class _CustomDictAndItemsHeaders:
            def __init__(self, data: dict[str, str]):
                self._data = data

            def items(self):
                return self._data.items()

        class _CustomDictAndGetHeaders:
            def __init__(self, data: dict[str, str]):
                self._data = data

            def get(self, key: str, default=None):
                return self._data.get(key, default)

        items_req = _FakeReq(_CustomDictAndItemsHeaders({"Authorization": "Bearer tok123", "X-Forwarded-For": "4.5.6.7"}))
        self.assertEqual(_get_header(items_req, "authorization"), "Bearer tok123")
        self.assertEqual(_get_header(items_req, "x-forwarded-for"), "4.5.6.7")

        get_req = _FakeReq(_CustomDictAndGetHeaders({"authorization": "Bearer tok456"}))
        self.assertEqual(_get_header(get_req, "Authorization"), "Bearer tok456")

        ns_req = _FakeReq(SimpleNamespace(Authorization="Bearer tok789"))
        self.assertEqual(_get_header(ns_req, "authorization"), "Bearer tok789")

    def test_view_authorized_image_bearer_auth_and_deprecated_query_headers(self):
        secret_tok = "valid_secret_token_b1_987"
        with tempfile.TemporaryDirectory() as tmpdir:
            priv_dir = Path(tmpdir)
            dummy_file = priv_dir / "view_test_photo.webp"
            dummy_file.write_bytes(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 32)

            class _MockViewImageService:
                status = {"provider": "mock", "available": True}

                def generate(self, scene="", user_name="", request_id="", **kwargs):
                    return {
                        "image_id": request_id or "view_test_photo",
                        "url": f"/api/image/view/{request_id or 'view_test_photo'}?token={secret_tok}",
                        "token": secret_tok,
                        "caption": "ok",
                    }

                def get_authorized_image(self, image_id, token):
                    if image_id == "view_test_photo.webp" and token == secret_tok:
                        return dummy_file, "ok"
                    if image_id == "expired_photo.webp" and token == secret_tok:
                        return None, "expired"
                    return None, "unauthorized"

            app = create_app(image_service=_MockViewImageService())
            with TestClient(app) as client:
                # 1. Valid Bearer auth returns 200, no Deprecation header, no-referrer, private no-store
                ok_bearer = client.get(
                    "/api/image/view/view_test_photo.webp",
                    headers={"Authorization": f"Bearer {secret_tok}"},
                )
                self.assertEqual(ok_bearer.status_code, 200)
                self.assertEqual(ok_bearer.headers.get("Referrer-Policy"), "no-referrer")
                self.assertEqual(ok_bearer.headers.get("Cache-Control"), "private, no-store")
                self.assertIsNone(ok_bearer.headers.get("Deprecation"))
                self.assertEqual(app.state.view_auth_counts, {"bearer": 1, "query_deprecated": 0})

                # 2. Invalid Bearer takes priority and does NOT downgrade to valid ?token=
                bad_bearer_with_query = client.get(
                    f"/api/image/view/view_test_photo.webp?token={secret_tok}",
                    headers={"Authorization": "Bearer wrong_token"},
                )
                self.assertEqual(bad_bearer_with_query.status_code, 403)
                self.assertEqual(bad_bearer_with_query.headers.get("Referrer-Policy"), "no-referrer")

                # 3. Empty Bearer without ?token= returns 403 cleanly
                empty_bearer = client.get(
                    "/api/image/view/view_test_photo.webp",
                    headers={"Authorization": "Bearer "},
                )
                self.assertEqual(empty_bearer.status_code, 403)
                self.assertEqual(empty_bearer.headers.get("Referrer-Policy"), "no-referrer")
                self.assertEqual(app.state.view_auth_counts, {"bearer": 1, "query_deprecated": 0})

                # 4. Deprecated ?token= works with Deprecation: true, Referrer-Policy, safe log, and counter
                with self.assertLogs("server", level="INFO") as cm:
                    ok_query = client.get(f"/api/image/view/view_test_photo.webp?token={secret_tok}")
                self.assertEqual(ok_query.status_code, 200)
                self.assertEqual(ok_query.headers.get("Deprecation"), "true")
                self.assertEqual(ok_query.headers.get("Referrer-Policy"), "no-referrer")
                self.assertEqual(ok_query.headers.get("Cache-Control"), "private, no-store")
                self.assertEqual(app.state.view_auth_counts, {"bearer": 1, "query_deprecated": 1})
                joined_logs = "\n".join(cm.output)
                self.assertIn("Deprecated query token auth used on /api/image/view/view_test_photo.webp", joined_logs)
                self.assertNotIn(secret_tok, joined_logs)

                # 5. Deprecated ?session= and non-Bearer Authorization fallback
                ok_session = client.get(f"/api/image/view/view_test_photo.webp?session={secret_tok}")
                self.assertEqual(ok_session.status_code, 200)
                self.assertEqual(ok_session.headers.get("Deprecation"), "true")
                self.assertEqual(ok_session.headers.get("Referrer-Policy"), "no-referrer")

                ok_non_bearer = client.get(
                    f"/api/image/view/view_test_photo.webp?token={secret_tok}",
                    headers={"Authorization": "Basic dXNlcjpwYXNz"},
                )
                self.assertEqual(ok_non_bearer.status_code, 200)
                self.assertEqual(ok_non_bearer.headers.get("Deprecation"), "true")
                self.assertEqual(app.state.view_auth_counts, {"bearer": 1, "query_deprecated": 3})

                # 6. Expired 404 includes Referrer-Policy: no-referrer
                expired_resp = client.get(
                    "/api/image/view/expired_photo.webp",
                    headers={"Authorization": f"Bearer {secret_tok}"},
                )
                self.assertEqual(expired_resp.status_code, 404)
                self.assertEqual(expired_resp.headers.get("Referrer-Policy"), "no-referrer")

                # 7. Homepage and JSON image endpoints emit Referrer-Policy: no-referrer
                home_resp = client.get("/")
                self.assertEqual(home_resp.status_code, 200)
                self.assertEqual(home_resp.headers.get("Referrer-Policy"), "no-referrer")

                cfg_resp = client.get("/api/image/config")
                self.assertEqual(cfg_resp.status_code, 200)
                self.assertEqual(cfg_resp.headers.get("Referrer-Policy"), "no-referrer")

                intent_resp = client.post("/api/image/intent", json={"message": "hello", "history": []})
                self.assertEqual(intent_resp.status_code, 200)
                self.assertEqual(intent_resp.headers.get("Referrer-Policy"), "no-referrer")

                img_resp = client.post(
                    "/api/image",
                    json={"scene": "coffee", "session_id": "s_hdr", "request_id": "req_hdr"},
                )
                self.assertEqual(img_resp.status_code, 200)
                self.assertEqual(img_resp.headers.get("Referrer-Policy"), "no-referrer")
                cancel_tok = img_resp.json()["cancel_token"]

                st_resp = client.get("/api/image/status/req_hdr")
                self.assertEqual(st_resp.status_code, 200)
                self.assertEqual(st_resp.headers.get("Referrer-Policy"), "no-referrer")

                cancel_bad = client.post("/api/image/cancel/req_hdr")
                self.assertEqual(cancel_bad.status_code, 403)
                self.assertEqual(cancel_bad.headers.get("Referrer-Policy"), "no-referrer")

                cancel_done = client.post(
                    "/api/image/cancel/req_hdr",
                    headers={"X-Cancel-Token": cancel_tok},
                )
                self.assertEqual(cancel_done.status_code, 409)
                self.assertEqual(cancel_done.headers.get("Referrer-Policy"), "no-referrer")


if __name__ == "__main__":
    unittest.main()
