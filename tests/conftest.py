"""Shared pytest fixtures isolating module singletons and registry/provider state."""

import copy
import sys
from pathlib import Path
from unittest.mock import NonCallableMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chat_core  # noqa: E402
import image_backend  # noqa: E402
import server  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _isolate_module_singletons():
    """Reset module-level singletons at module boundaries while keeping intra-module warmup fast."""
    chat_core._GLOBAL_INTENT_CLASSIFIER = None
    server.runtime = None
    server.image_runtime = None
    yield
    chat_core._GLOBAL_INTENT_CLASSIFIER = None
    server.runtime = None
    server.image_runtime = None


@pytest.fixture(autouse=True)
def _isolate_test_state():
    """Snapshot and restore mutated singletons, server globals, and image_backend registries."""
    prev_classifier = chat_core._GLOBAL_INTENT_CLASSIFIER
    prev_clf_state = None
    if prev_classifier is not None and isinstance(prev_classifier, chat_core.ONNXIntentClassifier):
        prev_clf_state = (
            prev_classifier._initialized,
            prev_classifier._init_error,
            prev_classifier._session,
            prev_classifier._tokenizer,
        )

    prev_server_runtime = server.runtime
    prev_server_image_runtime = server.image_runtime
    prev_server_private_dir = server.PRIVATE_GENERATED_DIR

    prev_private_dir = image_backend.PRIVATE_GENERATED_DIR
    prev_generated_dir = image_backend.GENERATED_DIR
    prev_registry_file = image_backend.REGISTRY_FILE
    prev_providers = dict(image_backend.PROVIDERS)
    prev_moss_registry = copy.deepcopy(image_backend.MOSS_ASSET_REGISTRY)
    prev_moss_aliases = dict(image_backend.MOSS_ASSET_ALIASES)

    yield

    current_classifier = chat_core._GLOBAL_INTENT_CLASSIFIER
    if current_classifier is not prev_classifier:
        if prev_classifier is not None:
            chat_core._GLOBAL_INTENT_CLASSIFIER = prev_classifier
        elif current_classifier is not None and (
            not isinstance(current_classifier, chat_core.ONNXIntentClassifier)
            or isinstance(current_classifier, NonCallableMock)
        ):
            chat_core._GLOBAL_INTENT_CLASSIFIER = None

    if (
        prev_clf_state is not None
        and chat_core._GLOBAL_INTENT_CLASSIFIER is prev_classifier
        and isinstance(prev_classifier, chat_core.ONNXIntentClassifier)
    ):
        (
            prev_classifier._initialized,
            prev_classifier._init_error,
            prev_classifier._session,
            prev_classifier._tokenizer,
        ) = prev_clf_state

    server.runtime = prev_server_runtime
    server.image_runtime = prev_server_image_runtime
    server.PRIVATE_GENERATED_DIR = prev_server_private_dir

    image_backend.PRIVATE_GENERATED_DIR = prev_private_dir
    image_backend.GENERATED_DIR = prev_generated_dir
    image_backend.REGISTRY_FILE = prev_registry_file

    if image_backend.PROVIDERS != prev_providers:
        image_backend.PROVIDERS.clear()
        image_backend.PROVIDERS.update(prev_providers)

    if image_backend.MOSS_ASSET_REGISTRY != prev_moss_registry:
        image_backend.MOSS_ASSET_REGISTRY.clear()
        image_backend.MOSS_ASSET_REGISTRY.update(prev_moss_registry)

    if image_backend.MOSS_ASSET_ALIASES != prev_moss_aliases:
        image_backend.MOSS_ASSET_ALIASES.clear()
        image_backend.MOSS_ASSET_ALIASES.update(prev_moss_aliases)
