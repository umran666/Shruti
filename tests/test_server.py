import unittest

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
        import asyncio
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
        import asyncio
        import threading
        import time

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


if __name__ == "__main__":
    unittest.main()
