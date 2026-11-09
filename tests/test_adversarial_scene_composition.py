"""Adversarial stress-test harness for scene enrichment and prompt composition.

Tests:
1. Multi-attribute combinatorial matrix:
   - Outfits: saree, lehenga, blazer, kurti, denim, gown
   - Environments: garden, beach, library, mountain, rooftop, office, festival, balcony
   - Lighting/Times: night, golden hour, rainy afternoon, sunrise, neon lights
   Total: 6 * 8 * 5 = 240 combinations.

2. Attribute preservation verification:
   - Verifies whether outfit, environment, and lighting attributes are preserved together without destruction.

3. Contradiction / conflicting token injection check:
   - Verifies whether conflicting tokens (e.g. 'indoors' or 'daylight' in outdoor night scenes) are injected.

4. Portrait vs Selfie token routing in ImageRuntime.generate():
   - is_selfie=False must contain 'natural candid portrait' and omit 'smartphone selfie'
   - is_selfie=True must contain 'smartphone selfie' and omit 'natural candid portrait'
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_backend import (  # noqa: E402
    ImageRuntime,
    enrich_scene_prompt,
)

OUTFITS = ["saree", "lehenga", "blazer", "kurti", "denim", "gown"]
ENVIRONMENTS = [
    "garden",
    "beach",
    "library",
    "mountain",
    "rooftop",
    "office",
    "festival",
    "balcony",
]
LIGHTING_TIMES = [
    "night",
    "golden hour",
    "rainy afternoon",
    "sunrise",
    "neon lights",
]

# Mapping of what counts as acceptable preservation for each attribute in the enriched output
# Either the exact term or a recognized canonical synonym
OUTFIT_SYNONYMS = {
    "saree": ["saree", "sari"],
    "lehenga": ["lehenga", "ghagra", "choli"],
    "blazer": ["blazer", "suit"],
    "kurti": ["kurti", "salwar", "anarkali", "traditional indian outfit"],
    "denim": ["denim", "jeans"],
    "gown": ["gown", "dress"],
}

ENV_SYNONYMS = {
    "garden": ["garden", "park", "lawn", "botanical"],
    "beach": ["beach", "ocean", "sea", "seaside", "coast"],
    "library": ["library", "bookshelf", "reading room"],
    "mountain": ["mountain", "hills", "alpine", "peak"],
    "rooftop": ["rooftop", "terrace", "balcony"],
    "office": ["office", "workplace", "desk"],
    "festival": ["festival", "celebration", "mela", "diwali"],
    "balcony": ["balcony", "terrace", "rooftop"],
}

LIGHTING_SYNONYMS = {
    "night": ["night", "midnight", "dark", "evening"],
    "golden hour": ["golden hour", "golden-hour", "sunset", "dusk"],
    "rainy afternoon": ["rain", "rainy", "monsoon"],
    "sunrise": ["sunrise", "dawn", "morning"],
    "neon lights": ["neon", "neon lights", "city lights"],
}

OUTDOOR_ENVS = {"garden", "beach", "mountain", "rooftop", "festival", "balcony"}
NIGHT_LIGHTS = {"night", "neon lights"}


class AdversarialSceneCompositionTest(unittest.TestCase):
    def setUp(self):
        self.runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

    def test_all_240_combinations_attribute_preservation(self):
        """Stress-test all 240 combinations to verify that outfit, environment,

        and lighting/time are preserved together without destruction.
        """
        failures = []
        tested_count = 0

        for outfit in OUTFITS:
            for env in ENVIRONMENTS:
                for lighting in LIGHTING_TIMES:
                    tested_count += 1
                    user_scene = f"{outfit} in a {env} at {lighting}"
                    enriched_text, _ = enrich_scene_prompt(user_scene, is_selfie=False)
                    enriched_lower = enriched_text.lower()

                    # Check outfit preservation
                    outfit_preserved = any(
                        syn in enriched_lower for syn in OUTFIT_SYNONYMS[outfit]
                    )
                    # Check env preservation
                    env_preserved = any(
                        syn in enriched_lower for syn in ENV_SYNONYMS[env]
                    )
                    # Check lighting preservation
                    lighting_preserved = any(
                        syn in enriched_lower for syn in LIGHTING_SYNONYMS[lighting]
                    )

                    missing = []
                    if not outfit_preserved:
                        missing.append(f"outfit '{outfit}'")
                    if not env_preserved:
                        missing.append(f"environment '{env}'")
                    if not lighting_preserved:
                        missing.append(f"lighting '{lighting}'")

                    if missing:
                        failures.append({
                            "input": user_scene,
                            "enriched": enriched_text,
                            "missing": missing,
                        })

        print(f"\n[Matrix Preservation Test] Total tested: {tested_count}, Failures: {len(failures)}")
        if failures:
            sample_failures = failures[:10]
            print("\nSample failures (first 10):")
            for f in sample_failures:
                print(f"  Input: {f['input']!r}")
                print(f"  Enriched: {f['enriched']!r}")
                print(f"  Missing: {', '.join(f['missing'])}\n")

        self.assertEqual(
            len(failures),
            0,
            f"{len(failures)} out of {tested_count} multi-attribute combinations lost user attributes! Sample: {failures[:5]}",
        )

    def test_conflicting_tokens_avoidance(self):
        """Verify that conflicting tokens (such as 'indoors' or 'daylight'

        when requesting an outdoor night scene) are never injected.
        """
        conflict_failures = []
        tested_count = 0

        for outfit in OUTFITS:
            for env in ENVIRONMENTS:
                for lighting in LIGHTING_TIMES:
                    tested_count += 1
                    user_scene = f"{outfit} in a {env} at {lighting}"
                    enriched_text, _ = enrich_scene_prompt(user_scene, is_selfie=False)
                    enriched_lower = enriched_text.lower()

                    # Outdoor check: outdoor envs must NOT have indoor tokens
                    if env in OUTDOOR_ENVS:
                        for bad_tok in ["indoors", "indoor room", "living room", "bedroom"]:
                            if bad_tok in enriched_lower:
                                conflict_failures.append({
                                    "input": user_scene,
                                    "conflict": f"outdoor environment '{env}' received indoor token '{bad_tok}'",
                                    "enriched": enriched_text,
                                })

                    # Night check: night scenes must NOT have daylight/sunny tokens
                    if lighting in NIGHT_LIGHTS:
                        for bad_tok in ["daylight", "sunny", "afternoon", "sunrise", "morning"]:
                            if bad_tok in enriched_lower:
                                conflict_failures.append({
                                    "input": user_scene,
                                    "conflict": f"night lighting '{lighting}' received daylight token '{bad_tok}'",
                                    "enriched": enriched_text,
                                })

        print(f"\n[Conflict Avoidance Test] Total tested: {tested_count}, Conflicts: {len(conflict_failures)}")
        if conflict_failures:
            print("\nSample conflicts:")
            for cf in conflict_failures[:5]:
                print(f"  Input: {cf['input']!r}")
                print(f"  Conflict: {cf['conflict']}")
                print(f"  Enriched: {cf['enriched']!r}\n")

        self.assertEqual(
            len(conflict_failures),
            0,
            f"{len(conflict_failures)} combinations injected conflicting tokens!",
        )

    def test_image_runtime_generate_portrait_versus_selfie(self):
        """Verify that ImageRuntime.generate() produces prompt strings containing

        'natural candid portrait' and omitting 'smartphone selfie' when is_selfie=False,
        and produces 'smartphone selfie' omitting 'natural candid portrait' when is_selfie=True.
        """
        test_scenes = [
            "red saree in a garden at night",
            "blazer in an office at golden hour",
            "kurti on a balcony at sunrise",
            "lehenga at a festival at night",
            "casual sweater indoors",
        ]

        for scene in test_scenes:
            # 1. is_selfie=False (Portrait mode)
            res_portrait = self.runtime.generate(
                scene=scene,
                user_name="Tester",
                is_selfie=False,
                request_id=f"portrait-{abs(hash(scene))}",
            )
            prompt_p = res_portrait["prompt"]

            self.assertIn(
                "natural candid portrait",
                prompt_p,
                f"Portrait prompt missing 'natural candid portrait' for scene '{scene}'",
            )
            self.assertNotIn(
                "smartphone selfie",
                prompt_p,
                f"Portrait prompt unexpectedly contains 'smartphone selfie' for scene '{scene}'",
            )
            self.assertNotIn(
                "holding the phone",
                prompt_p,
                f"Portrait prompt unexpectedly contains 'holding the phone' for scene '{scene}'",
            )
            self.assertFalse(res_portrait["is_selfie"])

            # 2. is_selfie=True (Selfie mode)
            res_selfie = self.runtime.generate(
                scene=scene,
                user_name="Tester",
                is_selfie=True,
                request_id=f"selfie-{abs(hash(scene))}",
            )
            prompt_s = res_selfie["prompt"]

            self.assertIn(
                "smartphone selfie",
                prompt_s,
                f"Selfie prompt missing 'smartphone selfie' for scene '{scene}'",
            )
            self.assertIn(
                "holding the phone",
                prompt_s,
                f"Selfie prompt missing 'holding the phone' for scene '{scene}'",
            )
            self.assertNotIn(
                "natural candid portrait",
                prompt_s,
                f"Selfie prompt unexpectedly contains 'natural candid portrait' for scene '{scene}'",
            )
            self.assertTrue(res_selfie["is_selfie"])


if __name__ == "__main__":
    unittest.main()
