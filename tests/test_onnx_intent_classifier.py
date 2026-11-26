"""Unit tests for CPU ONNXIntentClassifier powered by Umranz/intent-classifier."""

import time

import pytest

from chat_core import (
    _MAX_INTENT_CHARS,
    ImageIntent,
    ONNXIntentClassifier,
    _format_location_phrase,
    classify_image_intent,
)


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


def test_free_pose_photo_and_indirect_right_now_routing(classifier):
    free_pose = classify_image_intent("I want a photo of you sitting on a sunlit balcony holding coffee")
    assert free_pose.is_explicit is True
    assert free_pose.is_selfie is False
    assert "sitting on a sunlit balcony" in free_pose.scene

    free_action = classify_image_intent("I want a photo of you to walk in a lush botanical garden")
    assert free_action.is_explicit is True
    assert free_action.is_selfie is False

    indirect = classify_image_intent("can i see you right now?")
    assert indirect.is_explicit is True
    assert indirect.scene == "candid portrait"
    assert indirect.is_selfie is False


def test_store_selfie_and_contextual_pronoun_scene_extraction(classifier):
    store_selfie = classify_image_intent("Send me a selfie picture of yours on a store")
    assert store_selfie.is_explicit is True
    assert store_selfie.is_selfie is True
    assert store_selfie.scene == "in a retail store"
    assert "yours" not in store_selfie.scene.lower()

    keep_yours = classify_image_intent("Send me a photo of you holding a mug like yours in a garden")
    assert keep_yours.is_explicit is True
    assert keep_yours.is_selfie is False
    assert "like yours" in keep_yours.scene.lower()


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("retail store", "in a retail store"),
        ("grocery store", "in a grocery store"),
        ("shopping mall", "in a shopping mall"),
        ("office meeting room", "in an office meeting room"),
        ("cozy bedroom", "in a cozy bedroom"),
        ("library", "in a library"),
        ("cafe", "at a cafe"),
        ("kitchen", "in a kitchen"),
        ("gym", "in a gym"),
        ("car interior", "in a car interior"),
        ("studio", "in a studio"),
        ("poolside", "by the poolside"),
        ("autumn leaves", "among autumn leaves"),
        ("in a botanical garden", "in a botanical garden"),
    ],
)
def test_format_location_phrase_articles_and_prepositions(location, expected):
    assert _format_location_phrase(location) == expected


@pytest.mark.parametrize(
    "msg",
    [
        "I need to print out some photos from my family vacation.",
        "I saw a photo exhibition today",
        "The photo album from high school is full of memories.",
        "Someone accidentally broke the photo glass.",
        "My friend is a professional photographer.",
        "Photography is a really cool hobby to have.",
        "camera settings",
    ],
)
def test_personal_and_archival_photo_mentions_return_none(classifier, msg):
    label, _ = classifier.classify(msg)
    assert label == "TEXT_CHAT"
    res = classify_image_intent(msg)
    assert res.is_explicit is False
    assert res.intent == ImageIntent.NONE


def test_input_capped_at_2000_chars(classifier):
    assert _MAX_INTENT_CHARS == 2000
    padded_chat = ("hello how are you " * 200) + " send me a selfie"
    assert len(padded_chat) > 2000
    label, _ = classifier.classify(padded_chat)
    assert label == "TEXT_CHAT"
    res_capped = classify_image_intent(padded_chat)
    assert res_capped.is_explicit is False
    assert res_capped.intent == ImageIntent.NONE

    t0 = time.perf_counter()
    res_fast = classify_image_intent("please send a photo " + ("very " * 2000) + "cozy bedroom")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.10
    assert res_fast.is_explicit is True


@pytest.mark.parametrize(
    "msg",
    [
        "send me a cute selfie",
        "take a sweet selfie",
        "show me a pretty picture",
        "can i see a cute pic",
        "Send me a sweet candid selfie",
    ],
)
def test_natural_adjective_modified_requests_trigger_explicitly(classifier, msg):
    label, _ = classifier.classify(msg)
    assert label == "IMAGE_GENERATION"
    res = classify_image_intent(msg)
    assert res.is_explicit is True
    assert res.intent == ImageIntent.EXPLICIT_SELFIE


@pytest.mark.parametrize(
    "msg",
    [
        "take a portrait photo",
        "quick selfie in bedroom",
    ],
)
def test_ambiguous_noun_phrases_stay_ambiguous(msg):
    res = classify_image_intent(msg)
    assert res.is_explicit is False
    assert res.intent == ImageIntent.AMBIGUOUS


def test_non_destructive_scene_preservation_and_store_canonicalization():
    paris = classify_image_intent("Send me a photo of you in Paris")
    assert paris.is_explicit is True
    assert "paris" in paris.scene.lower()
    assert "city street" not in paris.scene.lower()

    cafe_pose = classify_image_intent("Send me a photo of you sitting in a cafe")
    assert cafe_pose.is_explicit is True
    assert cafe_pose.scene == "sitting in a cafe"

    garden_pose = classify_image_intent("Send me a photo of you standing in a garden")
    assert garden_pose.is_explicit is True
    assert garden_pose.scene == "standing in a garden"

    dept_store = classify_image_intent("Send me a photo of you in a department store")
    assert dept_store.is_explicit is True
    assert dept_store.scene == "in a department store"

    boutique = classify_image_intent("Send me a photo of you at a boutique")
    assert boutique.is_explicit is True
    assert boutique.scene == "at a boutique"

    broken_store = classify_image_intent("Send me a selfie picture of yours on a store")
    assert broken_store.is_explicit is True
    assert broken_store.is_selfie is True
    assert broken_store.scene == "in a retail store"
