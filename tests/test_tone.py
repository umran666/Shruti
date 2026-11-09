import copy
import unittest

from chat_core import select_tone


def conversation(*user_messages):
    history = []
    for message in user_messages:
        history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": "I'm listening."},
        ])
    return history


class ToneTests(unittest.TestCase):
    def test_clear_user_cues_choose_the_corresponding_non_graphic_tone(self):
        cases = [
            ("Hello, how was your day?", "casual"),
            ("I miss you", "affectionate"),
            ("I need a hug", "affectionate"),
            ("Flirt with me", "playful"),
            ("You're cute", "playful"),
            ("I love you", "romantic"),
            ("Kiss me", "romantic"),
            ("Hold me close", "romantic"),
            ("I'm feeling amorous", "romantic"),
            ("tumse pyaar karta hoon", "romantic"),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, []), expected)

    def test_case_whitespace_and_curly_apostrophes_do_not_hide_cues(self):
        for message, expected in [
            ("  I LOVE YOU!  ", "romantic"),
            ("You’re cute", "playful"),
            ("I’m feeling amorous", "romantic"),
        ]:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, []), expected)

    def test_explicit_boundaries_override_romantic_history_and_current_cues(self):
        history = conversation("I love you")
        for message in [
            "Stop flirting",
            "I don't want to flirt",
            "Don't call me baby",
            "No romance, please",
            "Don't say I love you",
            "Never say I love you",
            "Don't be romantic. I love you as a friend.",
            "Let's keep it casual",
            "Not in the mood for romance",
            "I'm not feeling romantic",
            "I'm not feeling amorous",
            "I'm not desirous of you",
            "I love you, but don't flirt with me",
            "Don't hug me",
            "Don't give me a hug",
            "Don't comfort me",
            "Don't hold me close",
            "Stop saying I miss you",
            "Never flirt with me",
        ]:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, history), "casual")

    def test_unrelated_negation_does_not_override_a_separate_positive_cue(self):
        for message in ["I am not tired; I love you", "Don't leave, I love you"]:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, []), "romantic")

    def test_neutral_new_topics_immediately_leave_the_old_romantic_tone(self):
        history = conversation("Kiss me", "Yes please")
        for message in [
            "Can you help me debug this Python error?",
            "Anyway, what's the weather?",
            "I love Python",
        ]:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, history), "casual")

    def test_the_latest_user_cue_overrides_previous_tone(self):
        self.assertEqual(select_tone("I miss you", conversation("Kiss me")), "affectionate")
        self.assertEqual(select_tone("Flirt with me", conversation("I miss you")), "playful")

    def test_short_followups_can_inherit_a_recent_user_cue(self):
        for message in ["Yes", "Yes please", "Keep going", "Tell me more"]:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, conversation("Kiss me")), "romantic")
        self.assertEqual(
            select_tone("Keep going", conversation("I love you", "Yes", "Yes please")),
            "romantic",
        )

    def test_followup_lookback_does_not_exceed_three_recent_user_turns(self):
        history = conversation("I love you", "Yes", "Yes please", "Keep going")
        self.assertEqual(select_tone("Tell me more", history), "casual")

    def test_a_stop_request_or_new_topic_also_resets_later_followups(self):
        for latest in ["Stop flirting", "Can you explain this Python error?"]:
            with self.subTest(latest=latest):
                self.assertEqual(select_tone("Yes please", conversation("Kiss me", latest)),
                                 "casual")

    def test_assistant_words_cannot_select_the_users_tone(self):
        history = [
            {"role": "user", "content": "How do dictionaries work in Python?"},
            {"role": "assistant", "content": "I love you. Kiss me."},
        ]
        self.assertEqual(select_tone("Yes please", history), "casual")

    def test_quoted_code_and_language_questions_do_not_trigger_romance(self):
        for message in [
            'She said "I love you". What does that mean?',
            "What does 'I love you' mean?",
            "Explain the phrase I love you.",
            "Translate I love you into French.",
            "`I love you` is a string in my program.",
            "```python\nprint('I love you')\n```",
            "She wrote “I love you” in the example.",
            "＂I love you＂ is a quoted example.",
            "Can you explain what I love you means?",
        ]:
            with self.subTest(message=message):
                self.assertEqual(select_tone(message, []), "casual")

    def test_conversations_are_isolated_and_input_history_is_not_mutated(self):
        history = conversation("I love you", "Yes")
        original = copy.deepcopy(history)
        self.assertEqual(select_tone("Yes please", history), "romantic")
        self.assertEqual(select_tone("Yes please", []), "casual")
        self.assertEqual(select_tone("Hello", []), "casual")
        self.assertEqual(history, original)


if __name__ == "__main__":
    unittest.main()
