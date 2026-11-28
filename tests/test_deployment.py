import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from huggingface_hub.errors import RepositoryNotFoundError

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


class DeployGateAndRollbackTests(unittest.TestCase):
    VALID_HEALTH = {
        "model_loaded": True,
        "model": smoke_space.MODEL_ID,
        "revision": smoke_space.MODEL_REVISION,
    }

    def _make_deploy_api(self, previous_sha="prev1234567890", commit_oid="newcommit12345"):
        api = mock.Mock()
        api.endpoint = "https://huggingface.co"
        api.whoami.return_value = {"name": deploy.ACCOUNT, "type": "user", "isPro": False}
        api.list_spaces.return_value = []
        pre_info = SimpleNamespace(private=False, sdk="gradio", sha=previous_sha) if previous_sha else None
        post_info = SimpleNamespace(private=False, sdk="gradio", sha=commit_oid)
        running = SimpleNamespace(stage="RUNNING", requested_hardware=deploy.HARDWARE, hardware=deploy.HARDWARE)
        building = SimpleNamespace(stage="BUILDING", requested_hardware=deploy.HARDWARE, hardware=None)

        if pre_info is None:
            not_found = RepositoryNotFoundError(
                "not found",
                response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co")),
            )
            api.space_info.side_effect = [not_found, post_info, post_info]
            api.get_space_runtime.side_effect = [building, building]
        else:
            api.space_info.side_effect = [pre_info, post_info, post_info]
            api.get_space_runtime.side_effect = [running, building, building]

        api.upload_folder.side_effect = [
            SimpleNamespace(oid=commit_oid),
            SimpleNamespace(oid="rollback999999"),
        ]
        return api

    def test_deploy_and_smoke_share_same_module_instance(self):
        self.assertIs(deploy.smoke_space, smoke_space)

    def test_pre_upload_checks_fail_closed_for_each_gate_and_missing_runner(self):
        expected_cmds = [
            [sys.executable, "-m", "ruff", "check", "."],
            ["node", "--test", "tests/frontend-lifecycle.mjs", "tests/multimodal-lifecycle.mjs"],
            [sys.executable, "-m", "pytest", "tests/", "--tb=short", "-q"],
        ]
        with mock.patch.object(deploy.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run_mock:
            deploy.run_pre_upload_checks()
        self.assertEqual([c.args[0] for c in run_mock.call_args_list], expected_cmds)
        for call in run_mock.call_args_list:
            self.assertEqual(call.kwargs.get("cwd"), deploy.ROOT)

        for fail_idx, label in enumerate(("ruff", "node", "pytest")):
            with self.subTest(failing_step=label):
                outcomes = [
                    SimpleNamespace(returncode=(1 if idx == fail_idx else 0))
                    for idx in range(fail_idx + 1)
                ]
                with mock.patch.object(deploy.subprocess, "run", side_effect=outcomes) as fail_mock:
                    with self.assertRaises(RuntimeError):
                        deploy.run_pre_upload_checks()
                self.assertEqual(fail_mock.call_count, fail_idx + 1)

        with mock.patch.object(deploy.subprocess, "run", side_effect=FileNotFoundError("node not found")):
            with self.assertRaisesRegex(RuntimeError, "node"):
                deploy.run_pre_upload_checks()

    def test_deploy_publish_aborts_before_upload_when_pre_upload_checks_fail(self):
        api = self._make_deploy_api()
        for fail_idx, label in enumerate(("ruff", "node", "pytest")):
            with self.subTest(failing_step=label):
                outcomes = [
                    SimpleNamespace(returncode=(1 if idx == fail_idx else 0))
                    for idx in range(fail_idx + 1)
                ]
                with (
                    mock.patch.object(deploy.subprocess, "run", side_effect=outcomes),
                    mock.patch.object(deploy, "HfApi", return_value=api),
                    mock.patch.object(deploy, "account_age", return_value=120),
                ):
                    with self.assertRaises(RuntimeError):
                        deploy.deploy(publish=True)
                api.create_repo.assert_not_called()
                api.upload_folder.assert_not_called()

    def test_deploy_check_only_remains_read_only_and_skips_pre_upload_checks(self):
        api = mock.Mock()
        api.whoami.return_value = {"name": deploy.ACCOUNT, "type": "user", "isPro": False}
        api.space_info.return_value = SimpleNamespace(private=False, sdk="gradio", sha="abc123")
        api.get_space_runtime.return_value = SimpleNamespace(
            stage="RUNNING", requested_hardware=deploy.HARDWARE, hardware=deploy.HARDWARE
        )
        api.list_spaces.return_value = []
        output = io.StringIO()
        with (
            mock.patch.object(deploy, "HfApi", return_value=api),
            mock.patch.object(deploy, "account_age", return_value=120),
            mock.patch.object(deploy.subprocess, "run") as run_mock,
            mock.patch.object(smoke_space, "run_smoke") as smoke_mock,
            contextlib.redirect_stdout(output),
        ):
            deploy.deploy(publish=False)
        run_mock.assert_not_called()
        smoke_mock.assert_not_called()
        api.upload_folder.assert_not_called()

    def test_deploy_publish_runs_live_smoke_and_emits_passed(self):
        api = self._make_deploy_api(previous_sha="prev1234567890", commit_oid="newcommit12345")
        smoke_report = {"stage": "RUNNING", "two_turn_memory_passed": True}
        output = io.StringIO()
        with (
            mock.patch.object(deploy.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run_mock,
            mock.patch.object(deploy, "HfApi", return_value=api),
            mock.patch.object(deploy, "account_age", return_value=120),
            mock.patch.object(smoke_space, "run_smoke", return_value=smoke_report) as smoke_mock,
            contextlib.redirect_stdout(output),
        ):
            deploy.deploy(publish=True)

        self.assertEqual(run_mock.call_count, 3)
        api.upload_folder.assert_called_once()
        smoke_mock.assert_called_once_with(
            generate=True,
            image=True,
            expected_commit="newcommit12345",
            wait_timeout=360.0,
            verify_security_headers=True,
            canary_cancel=True,
        )
        events = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
        final_event = events[-1]
        self.assertEqual(final_event["gpu_smoke_test"], "passed")
        self.assertEqual(final_event["live_smoke"], smoke_report)

    def test_deploy_publish_rolls_back_and_exits_nonzero_when_live_smoke_fails(self):
        api = self._make_deploy_api(previous_sha="prev1234567890", commit_oid="badcommit98765")
        seen_rollback_state = {}

        def fake_snapshot_download(**kwargs):
            snap_root = Path(kwargs["local_dir"])
            (snap_root / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
            (snap_root / ".cache" / "huggingface" / "metadata").write_text("meta", encoding="utf-8")
            (snap_root / "server.py").write_text("# previous snapshot", encoding="utf-8")
            return str(snap_root)

        def fake_upload_folder(**kwargs):
            if api.upload_folder.call_count == 1:
                return SimpleNamespace(oid="badcommit98765")
            folder = Path(kwargs["folder_path"])
            seen_rollback_state["cache_exists"] = (folder / ".cache").exists()
            seen_rollback_state["server_exists"] = (folder / "server.py").is_file()
            return SimpleNamespace(oid="rollback999999")

        api.upload_folder.side_effect = fake_upload_folder
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            mock.patch.object(deploy.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            mock.patch.object(deploy, "HfApi", return_value=api),
            mock.patch.object(deploy, "account_age", return_value=120),
            mock.patch.object(deploy, "snapshot_download", side_effect=fake_snapshot_download) as snap_mock,
            mock.patch.object(smoke_space, "run_smoke", side_effect=RuntimeError("smoke failed")),
            mock.patch("sys.argv", ["deploy.py", "--publish"]),
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            exit_code = deploy.main()

        self.assertEqual(exit_code, 1)
        snap_mock.assert_called_once()
        self.assertEqual(snap_mock.call_args.kwargs["repo_id"], deploy.REPO_ID)
        self.assertEqual(snap_mock.call_args.kwargs["repo_type"], "space")
        self.assertEqual(snap_mock.call_args.kwargs["revision"], "prev1234567890")
        self.assertEqual(api.upload_folder.call_count, 2)
        self.assertFalse(seen_rollback_state.get("cache_exists"))
        self.assertTrue(seen_rollback_state.get("server_exists"))
        rb_kwargs = api.upload_folder.call_args_list[1].kwargs
        self.assertEqual(rb_kwargs["delete_patterns"], "*")
        self.assertEqual(
            rb_kwargs["ignore_patterns"],
            [".git", ".git/**", ".cache", ".cache/**", ".huggingface", ".huggingface/**"],
        )
        self.assertIn("badcommi", rb_kwargs["commit_message"])
        self.assertIn("prev1234", rb_kwargs["commit_message"])
        events = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(events[-1]["gpu_smoke_test"], "failed")
        self.assertTrue(events[-1]["rollback"]["restored"])

    def test_deploy_publish_handles_missing_previous_sha_and_rollback_exception(self):
        api_initial = self._make_deploy_api(previous_sha=None, commit_oid="firstcommit111")
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            mock.patch.object(deploy.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            mock.patch.object(deploy, "HfApi", return_value=api_initial),
            mock.patch.object(deploy, "account_age", return_value=120),
            mock.patch.object(deploy, "snapshot_download") as snap_mock,
            mock.patch.object(smoke_space, "run_smoke", side_effect=RuntimeError("initial smoke boom")),
            mock.patch("sys.argv", ["deploy.py", "--publish"]),
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            exit_code = deploy.main()
        self.assertEqual(exit_code, 1)
        api_initial.create_repo.assert_called_once()
        snap_mock.assert_not_called()
        self.assertEqual(api_initial.upload_folder.call_count, 1)

        api_rb_fail = self._make_deploy_api(previous_sha="prev1234567890", commit_oid="badcommit22222")
        stdout_buf2 = io.StringIO()
        stderr_buf2 = io.StringIO()
        with (
            mock.patch.object(deploy.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            mock.patch.object(deploy, "HfApi", return_value=api_rb_fail),
            mock.patch.object(deploy, "account_age", return_value=120),
            mock.patch.object(deploy, "snapshot_download", side_effect=OSError("snapshot network error")),
            mock.patch.object(smoke_space, "run_smoke", side_effect=RuntimeError("smoke failed")),
            mock.patch("sys.argv", ["deploy.py", "--publish"]),
            contextlib.redirect_stdout(stdout_buf2),
            contextlib.redirect_stderr(stderr_buf2),
        ):
            exit_code2 = deploy.main()
        self.assertEqual(exit_code2, 1)
        events2 = [json.loads(line) for line in stdout_buf2.getvalue().splitlines() if line.strip()]
        self.assertFalse(events2[-1]["rollback"]["restored"])
        self.assertIn("snapshot network error", events2[-1]["rollback"]["error"])
        self.assertIn("prev1234567890", stderr_buf2.getvalue())

    def test_wait_for_space_running_polls_until_commit_and_fails_on_terminal_stages(self):
        api = mock.Mock()
        api.space_info.side_effect = [
            SimpleNamespace(private=False, sha="old"),
            SimpleNamespace(private=False, sha="target123"),
            SimpleNamespace(private=False, sha="target123"),
        ]
        api.get_space_runtime.side_effect = [
            SimpleNamespace(stage="RUNNING", requested_hardware="zero-a10g", hardware="zero-a10g"),
            SimpleNamespace(stage="BUILDING", requested_hardware="zero-a10g", hardware=None),
            SimpleNamespace(stage="RUNNING", requested_hardware="zero-a10g", hardware="zero-a10g"),
        ]
        with mock.patch.object(smoke_space.time, "sleep") as sleep_mock:
            info, runtime = smoke_space.wait_for_space_running(
                api, expected_commit="target123", timeout=30.0, poll_interval=1.0
            )
        self.assertEqual(info.sha, "target123")
        self.assertEqual(runtime.stage, "RUNNING")
        self.assertEqual(sleep_mock.call_count, 2)

        for stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"):
            with self.subTest(stage=stage):
                err_api = mock.Mock()
                err_api.space_info.return_value = SimpleNamespace(private=False, sha="target123")
                err_api.get_space_runtime.return_value = SimpleNamespace(
                    stage=stage, requested_hardware="zero-a10g", hardware=None
                )
                with mock.patch.object(smoke_space.time, "sleep") as err_sleep:
                    with self.assertRaisesRegex(RuntimeError, stage):
                        smoke_space.wait_for_space_running(
                            err_api, expected_commit="target123", timeout=60.0, poll_interval=5.0
                        )
                err_sleep.assert_not_called()

        timeout_api = mock.Mock()
        timeout_api.space_info.return_value = SimpleNamespace(private=False, sha="target123")
        timeout_api.get_space_runtime.return_value = SimpleNamespace(
            stage="BUILDING", requested_hardware="zero-a10g", hardware=None
        )
        with self.assertRaisesRegex(RuntimeError, r"(?i)timed out|timeout"):
            smoke_space.wait_for_space_running(
                timeout_api, expected_commit="target123", timeout=0.0, poll_interval=0.01
            )

    def test_wait_for_space_running_checks_runtime_raw_sha_and_domain_ready(self):
        api = mock.Mock()
        api.space_info.side_effect = [
            SimpleNamespace(private=False, sha="target123"),
            SimpleNamespace(private=False, sha="target123"),
            SimpleNamespace(private=False, sha="target123"),
            SimpleNamespace(private=False, sha="target123"),
        ]
        api.get_space_runtime.side_effect = [
            SimpleNamespace(
                stage="RUNNING",
                requested_hardware="zero-a10g",
                hardware="zero-a10g",
                raw={"sha": "old"},
            ),
            SimpleNamespace(
                stage="BUILD_ERROR",
                requested_hardware="zero-a10g",
                hardware=None,
                raw={"sha": "old"},
            ),
            SimpleNamespace(
                stage="RUNNING",
                requested_hardware="zero-a10g",
                hardware="zero-a10g",
                raw={"sha": "target123", "domains": [{"domain": "x.hf.space", "stage": "PENDING"}]},
            ),
            SimpleNamespace(
                stage="RUNNING",
                requested_hardware="zero-a10g",
                hardware="zero-a10g",
                raw={"sha": "target123", "domains": [{"domain": "x.hf.space", "stage": "READY"}]},
            ),
        ]
        with mock.patch.object(smoke_space.time, "sleep") as sleep_mock:
            info, runtime = smoke_space.wait_for_space_running(
                api, expected_commit="target123", timeout=30.0, poll_interval=1.0
            )
        self.assertEqual(info.sha, "target123")
        self.assertEqual(runtime.raw["sha"], "target123")
        self.assertEqual(runtime.raw["domains"][0]["stage"], "READY")
        self.assertEqual(sleep_mock.call_count, 3)

    def test_smoke_health_retries_transient_502_503_when_waiting_and_fails_immediately_when_not(self):
        api = mock.Mock()
        api.space_info.return_value = SimpleNamespace(private=False, sha="commit123")
        api.get_space_runtime.return_value = SimpleNamespace(
            stage="RUNNING",
            requested_hardware="zero-a10g",
            hardware="zero-a10g",
            raw={"sha": "commit123", "domains": [{"stage": "READY"}]},
        )
        real_client_cls = httpx.Client

        def _make_health_factory(outcomes, recorded):
            idx = {"n": 0}

            def handler(request):
                recorded.append(request)
                pos = min(idx["n"], len(outcomes) - 1)
                idx["n"] += 1
                item = outcomes[pos]
                if isinstance(item, Exception):
                    raise item
                if item == 200:
                    return httpx.Response(200, json=self.VALID_HEALTH)
                return httpx.Response(item, text="bad gateway")

            return lambda **kwargs: real_client_cls(transport=httpx.MockTransport(handler))

        retry_requests = []
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(smoke_space.time, "sleep") as sleep_mock,
            mock.patch.object(
                smoke_space.httpx,
                "Client",
                side_effect=_make_health_factory(
                    [httpx.ConnectError("edge reset"), 502, 503, 200],
                    retry_requests,
                ),
            ),
        ):
            report = smoke_space.run_smoke(wait_timeout=10.0, poll_interval=0.1)
        self.assertEqual(report["anonymous_health_status"], 200)
        self.assertEqual(len(retry_requests), 4)
        self.assertEqual(sleep_mock.call_count, 3)

        no_retry_requests = []
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(smoke_space.time, "sleep") as no_sleep,
            mock.patch.object(
                smoke_space.httpx,
                "Client",
                side_effect=_make_health_factory([502, 200], no_retry_requests),
            ),
        ):
            with self.assertRaises(httpx.HTTPStatusError):
                smoke_space.run_smoke(wait_timeout=0.0)
        self.assertEqual(len(no_retry_requests), 1)
        no_sleep.assert_not_called()

    def test_smoke_image_uses_bearer_header_and_fails_closed(self):
        api = mock.Mock()
        api.space_info.return_value = SimpleNamespace(private=False, sha="commit123")
        api.get_space_runtime.return_value = SimpleNamespace(
            stage="RUNNING", requested_hardware="zero-a10g", hardware="zero-a10g"
        )

        class FakeJob:
            def __init__(self, result_val):
                self._res = result_val

            def result(self, timeout=120):
                return self._res

            def done(self):
                return True

            def cancel(self):
                pass

        real_client_cls = httpx.Client

        def _make_httpx_factory(recorded, view_status=200, view_headers=None, view_body=b"W" * 2048):
            hdrs = {"Referrer-Policy": "no-referrer", "content-type": "image/webp"}
            if view_headers is not None:
                hdrs = view_headers

            def handler(request):
                recorded.append(request)
                if request.url.path == "/health":
                    return httpx.Response(200, json=self.VALID_HEALTH)
                if request.url.path.startswith("/api/image/view/"):
                    return httpx.Response(view_status, content=view_body, headers=hdrs)
                return httpx.Response(404)

            return lambda **kwargs: real_client_cls(transport=httpx.MockTransport(handler))

        recorded = []
        gc_client = mock.Mock()
        gc_client.submit.return_value = FakeJob({
            "image_id": "imgabc123",
            "token": "cap-secret-999",
            "url": "/api/image/view/imgabc123?token=cap-secret-999",
            "status": "completed",
        })
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(smoke_space, "get_token", return_value="hf_test"),
            mock.patch("gradio_client.Client", return_value=gc_client),
            mock.patch.object(smoke_space.httpx, "Client", side_effect=_make_httpx_factory(recorded)),
        ):
            report = smoke_space.run_smoke(image=True)

        view_reqs = [r for r in recorded if r.url.path.startswith("/api/image/view/")]
        self.assertEqual(len(view_reqs), 1)
        self.assertEqual(view_reqs[0].url.path, "/api/image/view/imgabc123")
        self.assertEqual(view_reqs[0].url.query, b"")
        self.assertEqual(view_reqs[0].headers.get("authorization"), "Bearer cap-secret-999")
        self.assertEqual(report["image_generation"]["view_status"], 200)
        self.assertEqual(report["image_generation"]["view_bytes"], 2048)

        for label, bad_kwargs in (
            ("non_200", {"view_status": 403}),
            ("missing_referrer_policy", {"view_headers": {"content-type": "image/webp"}}),
            ("too_small", {"view_body": b"tiny"}),
        ):
            with self.subTest(case=label):
                bad_recorded = []
                with (
                    mock.patch.object(smoke_space, "HfApi", return_value=api),
                    mock.patch.object(smoke_space, "get_token", return_value="hf_test"),
                    mock.patch("gradio_client.Client", return_value=gc_client),
                    mock.patch.object(
                        smoke_space.httpx,
                        "Client",
                        side_effect=_make_httpx_factory(bad_recorded, **bad_kwargs),
                    ),
                ):
                    with self.assertRaises(RuntimeError):
                        smoke_space.run_smoke(image=True)

        # Missing capability token or uppercase FAILED/CANCELLED terminal status must fail closed
        for label, bad_payload, err_regex in (
            (
                "missing_token",
                {"image_id": "imgabc123", "url": "/api/image/view/imgabc123", "status": "completed"},
                r"capability token",
            ),
            (
                "uppercase_failed",
                {"status": "FAILED", "image_id": "img1", "token": "tok1"},
                r"terminal status FAILED",
            ),
            (
                "uppercase_cancelled",
                {"status": "CANCELLED", "image_id": "img1", "token": "tok1"},
                r"terminal status CANCELLED",
            ),
        ):
            with self.subTest(case=label):
                gc_bad = mock.Mock()
                gc_bad.submit.return_value = FakeJob(bad_payload)
                with (
                    mock.patch.object(smoke_space, "HfApi", return_value=api),
                    mock.patch.object(smoke_space, "get_token", return_value="hf_test"),
                    mock.patch("gradio_client.Client", return_value=gc_bad),
                    mock.patch.object(smoke_space.httpx, "Client", side_effect=_make_httpx_factory([])),
                ):
                    with self.assertRaisesRegex(RuntimeError, err_regex):
                        smoke_space.run_smoke(image=True)
                gc_bad.close.assert_called_once()

        # Incomplete image job gets cancelled in finally if result() raises
        unfinished_job = mock.Mock()
        unfinished_job.result.side_effect = TimeoutError("timed out")
        unfinished_job.done.return_value = False
        gc_timeout = mock.Mock()
        gc_timeout.submit.return_value = unfinished_job
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(smoke_space, "get_token", return_value="hf_test"),
            mock.patch("gradio_client.Client", return_value=gc_timeout),
            mock.patch.object(smoke_space.httpx, "Client", side_effect=_make_httpx_factory([])),
        ):
            with self.assertRaises(TimeoutError):
                smoke_space.run_smoke(image=True)
        unfinished_job.cancel.assert_called_once()
        gc_timeout.close.assert_called_once()

    def test_smoke_generate_prints_single_json_and_verifies_security_headers_and_canary(self):
        api = mock.Mock()
        api.space_info.return_value = SimpleNamespace(private=False, sha="commit123")
        api.get_space_runtime.return_value = SimpleNamespace(
            stage="RUNNING", requested_hardware="zero-a10g", hardware="zero-a10g"
        )

        class FakeChatJob:
            def __init__(self, reply):
                self._reply = reply

            def __iter__(self):
                yield self._reply

            def result(self, timeout=90):
                return self._reply

            def done(self):
                return True

            def cancel(self):
                pass

        gc_client = mock.Mock()
        gc_client.submit.side_effect = [FakeChatJob("noted"), FakeChatJob("marigold")]

        canary_mode = {"allow": False}

        def handler(request):
            if request.url.path == "/health":
                return httpx.Response(200, json=self.VALID_HEALTH)
            if request.url.path == "/":
                return httpx.Response(200, text="<html></html>", headers={"Referrer-Policy": "no-referrer"})
            if request.url.path == "/api/image/intent":
                payload = json.loads(request.content.decode("utf-8"))
                if payload["message"] == "photo?":
                    return httpx.Response(
                        200,
                        json={"intent": "ambiguous", "is_explicit": False},
                        headers={"Referrer-Policy": "no-referrer"},
                    )
                return httpx.Response(
                    200,
                    json={"intent": "explicit_selfie", "is_explicit": True},
                    headers={"Referrer-Policy": "no-referrer"},
                )
            if request.url.path == "/api/image":
                if not canary_mode["allow"]:
                    return httpx.Response(429, json={"detail": "Rate limit"})
                return httpx.Response(
                    200,
                    json={"status": "queued", "job_id": "job123", "cancel_token": "ctok-9"},
                )
            if request.url.path == "/api/image/cancel/job123":
                self.assertEqual(request.headers.get("x-cancel-token"), "ctok-9")
                return httpx.Response(200, json={"status": "cancelled", "job_id": "job123"})
            return httpx.Response(404)

        real_client_cls = httpx.Client
        output = io.StringIO()
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(smoke_space, "get_token", return_value="hf_test"),
            mock.patch("gradio_client.Client", return_value=gc_client),
            mock.patch.object(
                smoke_space.httpx,
                "Client",
                side_effect=lambda **kwargs: real_client_cls(transport=httpx.MockTransport(handler)),
            ),
            mock.patch("sys.argv", ["smoke_space.py", "--generate"]),
            contextlib.redirect_stdout(output),
        ):
            smoke_space.main()

        lines = [line for line in output.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        parsed = json.loads(lines[0])
        self.assertTrue(parsed["two_turn_memory_passed"])

        # Check verify_security_headers=True and canary_cancel=True (429 warning + 200 cancelled)
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(
                smoke_space.httpx,
                "Client",
                side_effect=lambda **kwargs: real_client_cls(transport=httpx.MockTransport(handler)),
            ),
        ):
            sec_report = smoke_space.run_smoke(verify_security_headers=True, canary_cancel=True)
        self.assertTrue(sec_report["security_headers"]["verified"])
        self.assertEqual(sec_report["cancel_canary"]["status"], "warning")

        canary_mode["allow"] = True
        with (
            mock.patch.object(smoke_space, "HfApi", return_value=api),
            mock.patch.object(
                smoke_space.httpx,
                "Client",
                side_effect=lambda **kwargs: real_client_cls(transport=httpx.MockTransport(handler)),
            ),
        ):
            ok_report = smoke_space.run_smoke(verify_security_headers=True, canary_cancel=True)
        self.assertEqual(ok_report["cancel_canary"]["status"], "cancelled")

    class _NoReconfigureStream:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            return self._inner.write(data)

        def flush(self):
            return self._inner.flush()

    class _FailingReconfigureStream(_NoReconfigureStream):
        def reconfigure(self, **kwargs):
            raise io.UnsupportedOperation("reconfigure unsupported")

    @classmethod
    def _make_cp1252_pair(cls, mode="without_reconfigure"):
        buf = io.BytesIO()
        raw = io.TextIOWrapper(buf, encoding="cp1252", errors="strict")
        if mode == "with_reconfigure":
            return buf, raw, raw
        if mode == "without_reconfigure":
            return buf, raw, cls._NoReconfigureStream(raw)
        return buf, raw, cls._FailingReconfigureStream(raw)

    def test_emit_falls_back_to_ascii_json_on_strict_cp1252_stream(self):
        buf = io.BytesIO()
        stream = io.TextIOWrapper(buf, encoding="cp1252", errors="strict")
        payload = {"reply": "Here's a photo for Pilot! 📸✨"}
        with contextlib.redirect_stdout(stream):
            deploy.emit(live_smoke=payload)
            stream.flush()
        decoded = buf.getvalue().decode("cp1252")
        self.assertEqual(json.loads(decoded), {"live_smoke": payload})
        stream.detach()

    def test_deploy_main_succeeds_with_emoji_live_smoke_on_strict_cp1252(self):
        emoji_smoke = {"stage": "RUNNING", "reply": "Here's a photo for Pilot! 📸✨"}
        for mode in ("with_reconfigure", "without_reconfigure", "reconfigure_unsupported"):
            with self.subTest(mode=mode):
                api = self._make_deploy_api(
                    previous_sha="prev1234567890",
                    commit_oid="newcommit12345",
                )
                out_buf, raw_out, stdout_stream = self._make_cp1252_pair(mode)
                _, raw_err, stderr_stream = self._make_cp1252_pair(mode)

                with (
                    mock.patch.object(
                        deploy.subprocess,
                        "run",
                        return_value=SimpleNamespace(returncode=0),
                    ),
                    mock.patch.object(deploy, "HfApi", return_value=api),
                    mock.patch.object(deploy, "account_age", return_value=120),
                    mock.patch.object(smoke_space, "run_smoke", return_value=emoji_smoke),
                    mock.patch("sys.argv", ["deploy.py", "--publish"]),
                    contextlib.redirect_stdout(stdout_stream),
                    contextlib.redirect_stderr(stderr_stream),
                ):
                    exit_code = deploy.main()
                    stdout_stream.flush()
                    stderr_stream.flush()

                self.assertEqual(exit_code, 0)
                if mode == "with_reconfigure":
                    self.assertEqual(raw_out.encoding.lower().replace("_", "-"), "utf-8")
                    self.assertEqual(raw_err.encoding.lower().replace("_", "-"), "utf-8")
                    raw_text = out_buf.getvalue().decode("utf-8")
                else:
                    raw_text = out_buf.getvalue().decode("cp1252")
                events = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
                self.assertEqual(events[-1]["gpu_smoke_test"], "passed")
                self.assertEqual(events[-1]["live_smoke"], emoji_smoke)
                raw_out.detach()
                raw_err.detach()

    def test_deploy_main_handles_emoji_error_on_strict_cp1252_stderr_without_reconfigure(self):
        api = self._make_deploy_api(previous_sha=None, commit_oid="firstcommit111")
        _, raw_out, stdout_stream = self._make_cp1252_pair("without_reconfigure")
        err_buf, raw_err, stderr_stream = self._make_cp1252_pair("without_reconfigure")
        with (
            mock.patch.object(
                deploy.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0),
            ),
            mock.patch.object(deploy, "HfApi", return_value=api),
            mock.patch.object(deploy, "account_age", return_value=120),
            mock.patch.object(
                smoke_space,
                "run_smoke",
                side_effect=RuntimeError("smoke failed 📸✨"),
            ),
            mock.patch("sys.argv", ["deploy.py", "--publish"]),
            contextlib.redirect_stdout(stdout_stream),
            contextlib.redirect_stderr(stderr_stream),
        ):
            exit_code = deploy.main()
            stdout_stream.flush()
            stderr_stream.flush()

        self.assertEqual(exit_code, 1)
        err_text = err_buf.getvalue().decode("cp1252")
        self.assertIn("Deployment stopped: Live smoke verification failed", err_text)
        raw_out.detach()
        raw_err.detach()

    def test_smoke_sanitize_image_result_redacts_token_and_cancel_token(self):
        sanitized = smoke_space._sanitize_image_result({
            "image_id": "img123",
            "token": "cap-secret-1",
            "cancel_token": "cancel-secret-2",
            "url": "/api/image/view/img123?token=cap-secret-1",
            "status": "completed",
        })
        self.assertEqual(sanitized["token"], "[redacted]")
        self.assertEqual(sanitized["cancel_token"], "[redacted]")
        self.assertEqual(sanitized["url"], "/api/image/view/img123")
        self.assertEqual(sanitized["image_id"], "img123")
        self.assertEqual(sanitized["status"], "completed")

    def test_smoke_normalizes_empty_auth_token_to_none(self):
        api = mock.Mock()
        api.space_info.return_value = SimpleNamespace(private=False, sha="commit123")
        api.get_space_runtime.return_value = SimpleNamespace(
            stage="RUNNING", requested_hardware="zero-a10g", hardware="zero-a10g"
        )

        class FakeChatJob:
            def __init__(self, reply):
                self._reply = reply

            def __iter__(self):
                yield self._reply

            def result(self, timeout=90):
                return self._reply

            def done(self):
                return True

            def cancel(self):
                pass

        real_client_cls = httpx.Client

        def handler(request):
            if request.url.path == "/health":
                return httpx.Response(200, json=self.VALID_HEALTH)
            return httpx.Response(404)

        for label, passed_token, cached_token in (
            ("explicit_empty_token", "", "hf_cached"),
            ("cached_empty_token", None, ""),
        ):
            with self.subTest(case=label):
                gc_client = mock.Mock()
                gc_client.submit.side_effect = [FakeChatJob("noted"), FakeChatJob("marigold")]
                with (
                    mock.patch.object(smoke_space, "HfApi", return_value=api),
                    mock.patch.object(smoke_space, "get_token", return_value=cached_token),
                    mock.patch("gradio_client.Client", return_value=gc_client) as client_cls,
                    mock.patch.object(
                        smoke_space.httpx,
                        "Client",
                        side_effect=lambda **kwargs: real_client_cls(
                            transport=httpx.MockTransport(handler)
                        ),
                    ),
                ):
                    report = smoke_space.run_smoke(generate=True, token=passed_token)
                self.assertTrue(report["two_turn_memory_passed"])
                client_cls.assert_called_once_with(smoke_space.REPO, token=None, verbose=False)
                gc_client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
