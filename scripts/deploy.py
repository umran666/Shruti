"""Check or publish only the approved public, free ZeroGPU Space."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.utils import get_session

ACCOUNT = "Umranz"
REPO_ID = f"{ACCOUNT}/Shruti-Soft-Chat"
HARDWARE = "zero-a10g"
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "server.py", "inference.py", "chat_core.py", "visitors.py", "image_service.py", "image_backend.py", "requirements.txt", "README.md",
)
ASSET_SUFFIXES = {
    ".html", ".css", ".js", ".svg", ".jpg", ".jpeg", ".png", ".webp", ".woff", ".woff2", ".json",
}


def emit(**values):
    print(json.dumps(values, default=str, ensure_ascii=False))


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
        if "generated" in relative.parts:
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
        commit_message="Deploy Shruti Soft Chat V3 Qwen Image 2.1 (GGUF DiT, structured scene, and native multimodal conditioning)",
    )
    info = api.space_info(REPO_ID)
    runtime = api.get_space_runtime(REPO_ID)
    verify_target(info, runtime)
    emit(
        url=f"https://huggingface.co/spaces/{REPO_ID}", commit=commit.oid,
        private=info.private, sdk=info.sdk, runtime=runtime_summary(runtime),
        source_uploaded=True, gpu_smoke_test="not performed by deployment script",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Read-only preflight (the default).")
    mode.add_argument("--publish", action="store_true", help="Create or update the approved public ZeroGPU Space.")
    args = parser.parse_args()
    try:
        deploy(publish=args.publish)
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        print(f"Deployment stopped: Hub HTTP {status} ({type(error).__name__}). No fallback attempted.", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Deployment stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
