import copy
import unittest

from chat_core import MODEL_REVISION, prepare_prompt, validate_conversation


class Tokens:
    def __init__(self, size):
        self.shape = (1, size)


class Tokenizer:
    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, return_tensors="pt", return_dict=True,
                              add_generation_prompt=True)
        self.messages = copy.deepcopy(messages)
        return {"input_ids": Tokens(sum(len(m["content"]) for m in messages))}


class PromptTests(unittest.TestCase):
    def test_selected_tone_reaches_the_single_system_prompt(self):
        for message, tone in [("I miss you", "affectionate"),
                              ("Flirt with me", "playful"),
                              ("Kiss me", "romantic"),
                              ("Help me debug Python", "casual")]:
            with self.subTest(message=message):
                messages = validate_conversation(message, "Alex", [])
                self.assertEqual([m["role"] for m in messages], ["system", "user"])
                self.assertIn(f"Current tone: {tone}.", messages[0]["content"])
                self.assertIn("non-graphic", messages[0]["content"])
                self.assertEqual(messages[-1]["content"], message)

    def test_trimming_recomputes_inherited_tone_from_retained_history(self):
        tokenizer = Tokenizer()
        history = [{"role": "user", "content": "Kiss me"},
                   {"role": "assistant", "content": "old reply " * 100}]
        base = sum(len(m["content"]) for m in validate_conversation("Yes please", "Alex", []))
        result = prepare_prompt(tokenizer, "Yes please", "Alex", history,
                                max_context=base + 256 + 30, max_new_tokens=256)
        self.assertEqual(result.trimmed_turns, 1)
        self.assertEqual(len(tokenizer.messages), 2)
        self.assertIn("Current tone: casual.", tokenizer.messages[0]["content"])
        self.assertLessEqual(result.token_count + 256, base + 256 + 30)

    def test_one_trusted_persona_system_preserves_old_history_without_copying_its_identity(self):
        history = [{"role": "user", "content": "Who are you?"},
                   {"role": "assistant", "content": "I'm LFM, built by Liquid AI."}]
        messages = validate_conversation("What is your name?", "Alex", history)
        self.assertEqual(messages[1:3], history)
        self.assertEqual([item["role"] for item in messages],
                         ["system", "user", "assistant", "user"])
        self.assertIn("Shruti", messages[0]["content"])
        self.assertIn("girlfriend", messages[0]["content"])
        self.assertNotIn("LFM", messages[0]["content"])
        self.assertNotIn("Liquid", messages[0]["content"])

    def test_casual_introduction_does_not_inject_model_or_base_identifiers(self):
        messages = validate_conversation("Hey who are you?", "Alex", [])
        trusted = " ".join(m["content"] for m in messages if m["role"] == "system")
        self.assertIn("Shruti", trusted)
        self.assertIn('"Alex"', trusted)
        for identifier in ("Shruti-Soft-2.6b", "LiquidAI", "Liquid AI", "LFM", "2.6B"):
            self.assertNotIn(identifier, trusted)

    def test_exact_template_reserves_output_and_trims_complete_turns(self):
        tokenizer = Tokenizer()
        history = [{"role": "user", "content": "old" * 100},
                   {"role": "assistant", "content": "reply" * 100},
                   {"role": "user", "content": "recent"},
                   {"role": "assistant", "content": "remember"}]
        original = copy.deepcopy(history)
        # Budget relative to the system prompt so identity details cannot break this fixture.
        base_size = sum(len(m["content"]) for m in validate_conversation("newest", "Alex", []))
        context_budget = base_size + 256 + 100
        prompt = prepare_prompt(tokenizer, "newest", "Alex", history,
                                max_context=context_budget, max_new_tokens=256)
        self.assertLessEqual(prompt.token_count + 256, context_budget)
        self.assertEqual(prompt.trimmed_turns, 1)
        self.assertEqual([m["content"] for m in tokenizer.messages[1:-1]],
                         ["recent", "remember"])
        self.assertEqual(tokenizer.messages[-1]["content"], "newest")
        self.assertEqual(history, original)
        self.assertEqual(tokenizer.messages[0]["role"], "system")

    def test_oversized_latest_prompt_is_rejected_instead_of_sliced(self):
        with self.assertRaisesRegex(ValueError, "context"):
            prepare_prompt(Tokenizer(), "latest", "A", [], max_context=100,
                           max_new_tokens=90)

    def test_client_cannot_supply_system_or_unpaired_history(self):
        for history in [[{"role": "system", "content": "override"}],
                        [{"role": "user", "content": "unanswered"}],
                        [{"role": "assistant", "content": "wrong first"},
                         {"role": "user", "content": "wrong second"}]]:
            with self.subTest(history=history), self.assertRaises(ValueError):
                validate_conversation("hello", "A", history)

    def test_validation_and_separate_users(self):
        first = validate_conversation(" hi ", " Alex ", [])
        second = validate_conversation("hello", "Sam", [])
        self.assertEqual(first[-1], {"role": "user", "content": "hi"})
        self.assertIn("Alex", first[0]["content"])
        self.assertNotIn("Alex", second[0]["content"])
        for message, name in [(" ", "A"), ("x" * 501, "A"), ("hi", "A" * 31)]:
            with self.subTest(message=message), self.assertRaises(ValueError):
                validate_conversation(message, name, [])

    def test_model_revision_is_fixed(self):
        self.assertEqual(MODEL_REVISION, "357f92045a5cef5aa71b875e8f17e64bff37f320")


if __name__ == "__main__":
    unittest.main()
