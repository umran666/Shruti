"""Check or publish only the approved public, free ZeroGPU Space."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.utils import get_session

ACCOUNT = "Umranz"
REPO_ID = f"{ACCOUNT}/Shruti-Soft-Chat"
HARDWARE = "zero-a10g"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import smoke_space  # noqa: E402

SOURCE_FILES = (
    "server.py", "inference.py", "chat_core.py", "visitors.py", "image_service.py", "image_backend.py", "requirements.txt", "README.md",
)
ASSET_SUFFIXES = {
    ".html", ".css", ".js", ".svg", ".jpg", ".jpeg", ".png", ".webp", ".woff", ".woff2", ".json",
}


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 when supported, ignoring non-reconfigurable streams."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (AttributeError, OSError, ValueError):
                pass


def _write_stderr(message: str) -> None:
    try:
        print(message, file=sys.stderr)
    except UnicodeEncodeError:
        print(message.encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr)


def emit(**values):
    try:
        print(json.dumps(values, default=str, ensure_ascii=False))
    except UnicodeEncodeError:
        print(json.dumps(values, default=str, ensure_ascii=True))


def run_pre_upload_checks(
    root: Path = ROOT,
    python_executable: str = sys.executable,
) -> list[dict]:
    """Run local lint, JS lifecycle tests, and pytest fail-closed before touching HF Hub."""
    checks = [
        ("ruff", [python_executable, "-m", "ruff", "check", "."]),
        ("node_tests", ["node", "--test", "tests/frontend-lifecycle.mjs", "tests/multimodal-lifecycle.mjs"]),
        ("pytest", [python_executable, "-m", "pytest", "tests/", "--tb=short", "-q"]),
    ]
    results = []
    for label, cmd in checks:
        try:
            proc = subprocess.run(cmd, cwd=root, check=False)
        except OSError as exc:
            raise RuntimeError(f"Pre-upload check '{label}' failed to launch ({cmd[0]}): {exc}") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"Pre-upload check '{label}' failed with exit code {proc.returncode}.")
        results.append({"check": label, "returncode": 0})
    return results


def rollback_space(
    api,
    repo_id: str = REPO_ID,
    previous_sha: str | None = None,
    failed_commit: str | None = None,
) -> dict:
    """Restore previous_sha snapshot if available; catch rollback errors so outer abort still runs."""
    if not previous_sha:
        return {
            "attempted": False,
            "restored": False,
            "reason": "no_previous_sha",
            "previous_sha": None,
            "failed_commit": failed_commit,
        }
    failed_short = (failed_commit or "unknown")[:8]
    prev_short = previous_sha[:8]
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            snapshot_dir = snapshot_download(
                repo_id=repo_id,
                repo_type="space",
                revision=previous_sha,
                local_dir=tmpdir,
            )
            local_cache = Path(snapshot_dir) / ".cache"
            if local_cache.exists():
                shutil.rmtree(local_cache, ignore_errors=True)
            rollback_commit = api.upload_folder(
                repo_id=repo_id,
                repo_type="space",
                folder_path=snapshot_dir,
                delete_patterns="*",
                ignore_patterns=[
                    ".git", ".git/**", ".cache", ".cache/**", ".huggingface", ".huggingface/**",
                ],
                commit_message=f"Rollback failed deploy {failed_short} to {prev_short}",
            )
        return {
            "attempted": True,
            "restored": True,
            "previous_sha": previous_sha,
            "failed_commit": failed_commit,
            "rollback_commit": getattr(rollback_commit, "oid", None),
        }
    except Exception as exc:
        return {
            "attempted": True,
            "restored": False,
            "previous_sha": previous_sha,
            "failed_commit": failed_commit,
            "error": str(exc),
            "manual_rollback": f"Restore revision {previous_sha} on {repo_id}",
        }


def upload_manifest():
    """Build exact paths, so a broad static glob cannot include credentials."""
    paths = list(SOURCE_FILES)
    asset_root = ROOT / "static"
    if not asset_root.is_dir() or asset_root.is_symlink():
        raise RuntimeError("The static directory must be a real local directory.")
    for path in sorted(asset_root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("Symbolic links are not allowed in deployed assets.")
        if path.is_dir():
            continue
        relative = path.relative_to(ROOT)
        if "generated" in relative.parts or relative.name.startswith("evaluation_"):
            continue
        if any(part.startswith(".") for part in relative.parts):
            raise RuntimeError("Hidden files or directories are not allowed in deployed assets.")
        if path.suffix.lower() not in ASSET_SUFFIXES:
            raise RuntimeError("An unsupported file is present in static; review the upload manifest.")
        paths.append(relative.as_posix())
    for relative in paths:
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Required upload file is missing or is a link: {relative}")
        if not path.resolve().is_relative_to(ROOT):
            raise RuntimeError("An upload file resolves outside the project directory.")
    return paths


def runtime_summary(runtime):
    return {
        "stage": runtime.stage,
        "hardware": runtime.hardware,
        "requested_hardware": runtime.requested_hardware,
    }


def verify_target(info, runtime):
    if info.private is not False:
        raise RuntimeError("Existing target is not public; refusing to change or upload it.")
    if info.sdk != "gradio":
        raise RuntimeError("Existing target does not use Gradio; refusing to change or upload it.")
    if runtime.requested_hardware != HARDWARE or runtime.hardware not in (None, HARDWARE):
        raise RuntimeError("Existing target is not exclusively configured for ZeroGPU; refusing to upload.")


def account_age(api):
    # OAuth whoami omits verification and creation date. The documented public
    # user overview provides createdAt without exposing an email address.
    response = get_session().get(
        f"{api.endpoint}/api/users/{ACCOUNT}/overview", timeout=20,
    )
    if response.status_code != 200:
        return None
    created = response.json().get("createdAt")
    if not created:
        return None
    timestamp = datetime.fromisoformat(created.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - timestamp).days


def deploy(publish=False):
    if publish:
        run_pre_upload_checks()

    api = HfApi()
    identity = api.whoami()
    if identity.get("name") != ACCOUNT or identity.get("type") != "user":
        raise RuntimeError(f"Authenticate locally as the personal account {ACCOUNT} before deployment.")
    age = account_age(api)
    if age is not None and age <= 30:
        raise RuntimeError("The free ZeroGPU account must be older than 30 days.")

    try:
        info = api.space_info(REPO_ID)
    except RepositoryNotFoundError as error:
        # Never treat 401/403 as permission to create or proof of absence.
        if error.response is None or error.response.status_code != 404:
            raise
        info = None
    target_runtime = None
    if info is not None:
        target_runtime = api.get_space_runtime(REPO_ID)
        verify_target(info, target_runtime)
        api.auth_check(REPO_ID, repo_type="space", write=True)

    slots = []
    for space in api.list_spaces(author=ACCOUNT):
        runtime = api.get_space_runtime(space.id)
        if HARDWARE in (runtime.hardware, runtime.requested_hardware):
            slots.append(space.id)
    limit = 10 if identity.get("isPro") else 2
    if info is None and len(slots) >= limit:
        raise RuntimeError("No ZeroGPU slot is available; refusing to provision any other hardware.")
    manifest = upload_manifest()
    emit(
        mode="publish" if publish else "check-only", account=ACCOUNT,
        is_pro=bool(identity.get("isPro")), account_age_days=age,
        email_verification="not exposed by OAuth API; Hub confirms eligibility on creation",
        repo=REPO_ID, target_exists=info is not None,
        zerogpu_slots_used=len(slots), zerogpu_slot_limit=limit,
        zerogpu_spaces=slots, upload_files=manifest,
    )
    if not publish:
        if target_runtime is not None:
            emit(runtime=runtime_summary(target_runtime))
        emit(url=f"https://huggingface.co/spaces/{REPO_ID}", published=False)
        return

    previous_sha = getattr(info, "sha", None) if info is not None else None
    if info is None:
        api.create_repo(
            repo_id=REPO_ID, repo_type="space", private=False,
            space_sdk="gradio", space_hardware=HARDWARE, exist_ok=False,
        )
    # Recheck immediately before uploading, including the just-created target.
    verify_target(api.space_info(REPO_ID), api.get_space_runtime(REPO_ID))
    commit = api.upload_folder(
        repo_id=REPO_ID, repo_type="space", folder_path=ROOT,
        allow_patterns=manifest,
        commit_message="Deploy Shruti Soft Chat: MOSS-Image-SFT Migration on ZeroGPU",
    )
    info = api.space_info(REPO_ID)
    runtime = api.get_space_runtime(REPO_ID)
    verify_target(info, runtime)

    try:
        live_smoke = smoke_space.run_smoke(
            generate=True,
            image=True,
            expected_commit=commit.oid,
            wait_timeout=360.0,
            verify_security_headers=True,
            canary_cancel=True,
        )
    except Exception as smoke_error:
        rollback = rollback_space(
            api,
            repo_id=REPO_ID,
            previous_sha=previous_sha,
            failed_commit=commit.oid,
        )
        emit(
            url=f"https://huggingface.co/spaces/{REPO_ID}",
            commit=commit.oid,
            previous_sha=previous_sha,
            source_uploaded=True,
            gpu_smoke_test="failed",
            smoke_error=str(smoke_error),
            rollback=rollback,
        )
        if rollback.get("restored"):
            rollback_note = f"Rolled back Space to {previous_sha}."
        elif previous_sha:
            rollback_note = f"Rollback failed; manual restore required to {previous_sha}."
        else:
            rollback_note = "No previous revision existed to roll back."
        raise RuntimeError(f"Live smoke verification failed: {smoke_error}. {rollback_note}") from smoke_error

    emit(
        url=f"https://huggingface.co/spaces/{REPO_ID}",
        commit=commit.oid,
        previous_sha=previous_sha,
        private=info.private,
        sdk=info.sdk,
        runtime=runtime_summary(runtime),
        source_uploaded=True,
        pre_upload_checks="passed",
        gpu_smoke_test="passed",
        live_smoke=live_smoke,
    )


def main():
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Read-only preflight (the default).")
    mode.add_argument("--publish", action="store_true", help="Create or update the approved public ZeroGPU Space.")
    args = parser.parse_args()
    try:
        deploy(publish=args.publish)
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        _write_stderr(
            f"Deployment stopped: Hub HTTP {status} ({type(error).__name__}). No fallback attempted."
        )
        return 1
    except (RuntimeError, ValueError, OSError) as error:
        _write_stderr(f"Deployment stopped: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
