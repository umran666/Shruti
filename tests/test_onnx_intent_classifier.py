"""Unit tests for CPU ONNXIntentClassifier powered by Umranz/intent-classifier."""

import pytest
from chat_core import ONNXIntentClassifier, classify_image_intent, ImageIntent


@pytest.fixture(scope="module")
def classifier():
    clf = ONNXIntentClassifier()
    assert clf.initialize() is True, f"Failed to initialize ONNX classifier: {clf._init_error}"
    return clf


def test_onnx_intent_classifier_loads(classifier):
    assert classifier._initialized is True
    assert classifier._session is not None
    assert classifier._tokenizer is not None


def test_onnx_intent_classifier_english_photo(classifier):
    label, conf = classifier.classify("send me a pic in black dress")
    assert label == "IMAGE_GENERATION"
    assert conf > 0.80


def test_onnx_intent_classifier_hinglish_selfie(classifier):
    label, conf = classifier.classify("apni cute selfie bhejo na")
    assert label == "IMAGE_GENERATION"
    assert conf > 0.80


def test_onnx_intent_classifier_casual_chat(classifier):
    label, conf = classifier.classify("how was your day?")
    assert label == "TEXT_CHAT"
    assert conf > 0.80


def test_onnx_intent_classifier_negation_trap(classifier):
    label, conf = classifier.classify("photo mat bhejna please")
    assert label == "TEXT_CHAT"
    assert conf > 0.70


def test_onnx_intent_classifier_user_photo_trap(classifier):
    label, conf = classifier.classify("I took a photo of sunset today")
    assert label == "TEXT_CHAT"
    assert conf > 0.80


def test_classify_image_intent_integration(classifier):
    # Test high-level wrapper
    res_img = classify_image_intent("send me a pic in black dress")
    assert res_img.is_explicit is True
    assert "black dress" in res_img.scene.lower() or res_img.intent == ImageIntent.EXPLICIT_SCENE

    res_chat = classify_image_intent("I am feeling tired today")
    assert res_chat.is_explicit is False
    assert res_chat.intent == ImageIntent.NONE


@pytest.mark.parametrize(
    "msg",
    [
        "Hey!",
        "hey",
        "hello",
        "how are you!",
        "how are you?",
        "what are you doing?",
        "tell me about yourself",
        "can we chat?",
        "good morning",
    ],
)
def test_casual_greetings_never_trigger_image_generation(classifier, msg):
    label, _ = classifier.classify(msg)
    assert label == "TEXT_CHAT", f"{msg!r} falsely classified as {label}"
    res = classify_image_intent(msg)
    assert res.is_explicit is False
    assert res.intent == ImageIntent.NONE


@pytest.mark.parametrize(
    "msg",
    [
        "Can you take a selfie for me? 💕",
        "I want to see your dress",
        "apni cute selfie bhejo na",
        "Kaisi lag rahi ho aaj, pic dikhao",
        "show me yourself in black lace lingerie",
        "send nudes",
        "take off your dress and send a selfie",
        "show me your boobs",
        "can i see you naked?",
    ],
)
def test_real_photo_requests_still_trigger(classifier, msg):
    label, _ = classifier.classify(msg)
    assert label == "IMAGE_GENERATION"
    res = classify_image_intent(msg)
    assert res.is_explicit is True
