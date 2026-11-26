import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx

from scripts import deploy, smoke_space


class PublicDeploymentTests(unittest.TestCase):
    def test_public_gradio_zerogpu_target_is_accepted(self):
        info = SimpleNamespace(private=False, sdk="gradio")
        runtime = SimpleNamespace(requested_hardware="zero-a10g", hardware="zero-a10g")
        deploy.verify_target(info, runtime)

    def test_nonpublic_target_and_paid_hardware_are_rejected(self):
        runtime = SimpleNamespace(requested_hardware="zero-a10g", hardware="zero-a10g")
        for private in (True, None):
            with self.subTest(private=private), self.assertRaisesRegex(RuntimeError, "public"):
                deploy.verify_target(SimpleNamespace(private=private, sdk="gradio"), runtime)
        for requested, active in (("a10g-small", "a10g-small"),
                                  ("zero-a10g", "a10g-small")):
            with self.subTest(requested=requested, active=active):
                with self.assertRaisesRegex(RuntimeError, "ZeroGPU"):
                    deploy.verify_target(
                        SimpleNamespace(private=False, sdk="gradio"),
                        SimpleNamespace(requested_hardware=requested, hardware=active),
                    )

    def run_smoke(self, health, status=200):
        api = mock.Mock()
        api.space_info.return_value = SimpleNamespace(private=False, sha="release")
        api.get_space_runtime.return_value = SimpleNamespace(
            stage="RUNNING", requested_hardware="zero-a10g", hardware="zero-a10g")
        api.whoami.return_value = {"name": "Umranz"}
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(status, json=health)

        client = httpx.Client(transport=httpx.MockTransport(respond))
        output = io.StringIO()
        with mock.patch.object(smoke_space, "HfApi", return_value=api) as factory:
            with mock.patch.object(smoke_space.httpx, "Client", return_value=client):
                with mock.patch("sys.argv", ["smoke_space.py"]):
                    with contextlib.redirect_stdout(output):
                        smoke_space.main()
            factory.assert_called_once_with(token=False)
        return json.loads(output.getvalue()), requests

    def test_public_smoke_uses_anonymous_metadata_and_health_access(self):
        health = {"model_loaded": True, "model": "Umranz/Shruti-Soft-2.6b",
                  "revision": "357f92045a5cef5aa71b875e8f17e64bff37f320"}
        report, requests = self.run_smoke(health)
        self.assertFalse(report["private"])
        self.assertEqual(report["anonymous_health_status"], 200)
        self.assertEqual(report["health"], health)
        self.assertEqual(len(requests), 1)
        self.assertNotIn("authorization", requests[0].headers)

    def test_public_smoke_rejects_wrong_or_unloaded_model(self):
        valid = {"model_loaded": True, "model": "Umranz/Shruti-Soft-2.6b",
                 "revision": "357f92045a5cef5aa71b875e8f17e64bff37f320"}
        for changed in ({"model_loaded": False}, {"model": "other/model"},
                        {"revision": "wrong"}):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                self.run_smoke({**valid, **changed})

    def test_public_smoke_rejects_blocked_anonymous_health(self):
        with self.assertRaises(httpx.HTTPStatusError):
            self.run_smoke({}, status=404)

    def test_public_smoke_requires_http_200_even_when_health_body_is_valid(self):
        valid = {"model_loaded": True, "model": "Umranz/Shruti-Soft-2.6b",
                 "revision": "357f92045a5cef5aa71b875e8f17e64bff37f320"}
        with self.assertRaisesRegex(RuntimeError, "HTTP 200"):
            self.run_smoke(valid, status=201)

    def test_upload_manifest_excludes_eval_outputs_scripts_and_secrets(self):
        manifest = deploy.upload_manifest()
        self.assertIn("server.py", manifest)
        self.assertIn("image_backend.py", manifest)
        self.assertIn("image_service.py", manifest)
        self.assertIn("requirements.txt", manifest)
        self.assertIn("README.md", manifest)
        legacy_name = "lust" + "ify"
        for p in manifest:
            self.assertFalse(p.startswith("scripts/"), f"Unexpected script in manifest: {p}")
            self.assertFalse(p.startswith("outputs/"), f"Unexpected output in manifest: {p}")
            self.assertNotIn("evaluation_", p, f"Unexpected evaluation artifact in manifest: {p}")
            self.assertNotIn(legacy_name, p.lower(), f"Unexpected legacy file in manifest: {p}")
            self.assertNotIn(".env", p.lower(), f"Unexpected env file in manifest: {p}")
            self.assertNotIn("generated", p.split("/"), f"Unexpected generated artifact in manifest: {p}")

    def test_requirements_pins_gradio_6_31_0(self):
        repo_root = Path(__file__).resolve().parent.parent
        reqs = [
            line.strip()
            for line in (repo_root / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn("gradio==6.31.0", reqs)

    def test_live_security_script_has_no_hardcoded_tokens(self):
        repo_root = Path(__file__).resolve().parent.parent
        script_text = (repo_root / "scripts" / "test_live_security.py").read_text(encoding="utf-8")
        self.assertNotIn("XNr_ElThg", script_text)
        self.assertNotIn("1bca53f6c", script_text)
        self.assertIn("SHRUTI_TEST_IMAGE_ID", script_text)
        self.assertIn("SHRUTI_TEST_TOKEN", script_text)


if __name__ == "__main__":
    unittest.main()
