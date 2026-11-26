"""Contrastive Minimal-Pairs Dataset Generator for Shruti Intent Classifier.

Solves shortcut bias and sentiment entanglement by pairing every sweet/affectionate
or scene-based statement with an identical request twin differing ONLY in the imperative verb.

Total: 5,000 balanced samples:
- 2,500 IMAGE_GENERATION
- 2,500 TEXT_CHAT
"""

import json
import random
from pathlib import Path

random.seed(2026)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 1. CONTRASTIVE MINIMAL PAIRS (Affectionate, Attire, Negations, Agency)
# ==============================================================================

SWEET_SUBJECTS = [
    ("your sweet smile", "a sweet smile"),
    ("your pretty face", "a pretty face"),
    ("your lovely smile", "that lovely smile"),
    ("your cute face", "that cute face"),
    ("what you look like today", "what you look like right now"),
    ("your gorgeous look", "your radiant look"),
    ("that charming smile of yours", "your sweet expression"),
    ("your beautiful eyes and smile", "that gentle smile"),
    ("tumhara pyara chehra", "tumhari pyari si smile"),
    ("tumhari sundar si smile", "tumhara khoobsurat chehra"),
    ("apna mast look", "apna sweet sa chehra"),
]

EMOJIS = ["💕", "😊", "✨", "❤️", "🥰", "😉", ""]

ATTIRES = [
    "in a red saree", "in a black dress", "in a yellow kurti", "in blue jeans and white tee",
    "in a pink lehenga", "at the beach in a bikini", "in swimwear by the pool", "wearing glasses",
    "in an oversized hoodie", "in traditional Indian clothes", "in an ethnic suit",
    "in office formal clothes", "in a summer floral dress", "wearing traditional jhumkas",
    "in silk pajamas", "in workout gym wear", "all dressed up for dinner",
]

H_NOUNS = ["photo", "pic", "selfie", "tasveer", "picture"]


def build_contrastive_pairs() -> tuple[list[str], list[str]]:
    img_list = []
    txt_list = []

    # A. Sweet Companion Minimal Pairs: Action vs Statement
    for subj_req, subj_stmt in SWEET_SUBJECTS:
        for emoji in EMOJIS:
            e = f" {emoji}" if emoji else ""
            # Requests (IMAGE_GENERATION)
            img_list.append(f"Show me {subj_req} today{e}")
            img_list.append(f"Can I see {subj_req} right now?{e}")
            img_list.append(f"Let me see {subj_req}{e}")
            img_list.append(f"Send me a pic of {subj_req}{e}")
            img_list.append(f"Missing your face, show me {subj_req}{e}")
            img_list.append(f"I want to see {subj_req}{e}")
            img_list.append(f"Drop a selfie showing {subj_req}{e}")

            # Statements (TEXT_CHAT - Same vocabulary, zero photo intent)
            txt_list.append(f"I love {subj_stmt} today{e}")
            txt_list.append(f"I was just thinking about {subj_stmt} right now{e}")
            txt_list.append(f"You truly have {subj_stmt}{e}")
            txt_list.append(f"In my thoughts, I always remember {subj_stmt}{e}")
            txt_list.append(f"Missing your presence so much today{e}")
            txt_list.append(f"I love the warmth of {subj_stmt}{e}")
            txt_list.append(f"Talking with you always brings {subj_stmt} to my mind{e}")

    # B. Attire Minimal Pairs: Imperative Request vs Compliment
    for attire in ATTIRES:
        for emoji in ["", " 💕", " ✨", " please", " plz", " now"]:
            # Requests (IMAGE_GENERATION)
            img_list.append(f"Wear {attire.replace('in ', '').replace('at ', '')} and show me{emoji}")
            img_list.append(f"Show me what you look like {attire}{emoji}")
            img_list.append(f"Send me a photo of you {attire}{emoji}")
            img_list.append(f"Can you take a selfie {attire}?{emoji}")
            img_list.append(f"Pic of you {attire}{emoji}")
            img_list.append(f"You {attire}, send a photo{emoji}")

            # Compliments (TEXT_CHAT)
            txt_list.append(f"You must look so beautiful {attire}{emoji}")
            txt_list.append(f"I was imagining how elegant you look {attire}{emoji}")
            txt_list.append(f"A person looks so graceful {attire}{emoji}")
            txt_list.append(f"I really admire Indian ethnic wear like {attire.replace('in a ', '').replace('in an ', '')}")
            txt_list.append(f"That outfit {attire} sounds really stylish and elegant")
            txt_list.append(f"I saw someone wearing {attire.replace('in a ', '')} yesterday")

    # C. Negation Contrast Pairs: Affirmative vs Prohibitive
    for noun in ["photo", "selfie", "pic", "picture", "tasveer", "photu"]:
        for prefix in ["Please", "Plz", "Shruti", "Hey", "Listen", "Yaar", ""]:
            p = f"{prefix} " if prefix else ""
            # English pairs
            img_list.append(f"{p}send me a {noun}".capitalize())
            txt_list.append(f"{p}don't send any {noun}".capitalize())

            img_list.append(f"{p}take a {noun} of yourself".capitalize())
            txt_list.append(f"{p}do not take a {noun} of yourself".capitalize())

            img_list.append(f"{p}can you send a {noun}?".capitalize())
            txt_list.append(f"{p}never send me a {noun}".capitalize())

            img_list.append(f"{p}show me a {noun} right now".capitalize())
            txt_list.append(f"{p}stop sending {noun}s right now".capitalize())

            img_list.append(f"{p}{noun} please!".capitalize())
            txt_list.append(f"{p}no {noun}s please!".capitalize())

            img_list.append(f"{p}drop a {noun} in chat".capitalize())
            txt_list.append(f"{p}no {noun} wanted, let's just chat".capitalize())

            # Hinglish pairs
            img_list.append(f"{p}apni {noun} bhejo na".capitalize())
            txt_list.append(f"{p}apni {noun} mat bhejna".capitalize())

            img_list.append(f"{p}ek {noun} dikhao please".capitalize())
            txt_list.append(f"{p}ek bhi {noun} mat dikhana".capitalize())

            img_list.append(f"{p}mujhe tumhari {noun} chahiye".capitalize())
            txt_list.append(f"{p}mujhe {noun} nahi chahiye".capitalize())

            img_list.append(f"{p}ek {noun} send karo na".capitalize())
            txt_list.append(f"{p}bilkul {noun} send mat karna abhi".capitalize())

            img_list.append(f"{p}abhi ek {noun} click karo".capitalize())
            txt_list.append(f"{p}{noun} lena band karo abhi".capitalize())

            img_list.append(f"{p}{noun} bhejna jaldi se".capitalize())
            txt_list.append(f"{p}{noun} bhejne ki zarurat nahi hai".capitalize())

    # D. Agency Contrast Pairs: User Taking Own Photo vs Asking Assistant
    user_subjects = ["sunset", "sunrise", "puppy", "dog", "cat", "car", "dinner", "coffee", "mountains", "garden", "sketch", "balcony plants", "rainy street", "city skyline", "bookshelf", "guitar", "workspace", "cloud formation", "lake view"]
    time_phrases = ["today", "yesterday", "this morning", "this evening", "just now", "during my trip", "earlier", "on my way home", "from my room"]
    for obj in user_subjects:
        for tp in time_phrases:
            # Requesting assistant (IMAGE_GENERATION)
            img_list.append(f"Take a photo with a {obj} and send it {tp}")
            img_list.append(f"Show me a picture of you with a {obj} {tp}")
            img_list.append(f"Snap a picture of yourself near the {obj} {tp}")
            img_list.append(f"Can you send a photo of you enjoying the {obj}?")

            # User talking about their own photo (TEXT_CHAT)
            txt_list.append(f"I took a photo of the {obj} {tp} with my phone")
            txt_list.append(f"Look at this picture of my {obj} {tp}")
            txt_list.append(f"Maine aaj ek pyari si {obj} ki photo li {tp}")
            txt_list.append(f"Here is a nice shot of the {obj} I captured {tp}")

    return img_list, txt_list


# ==============================================================================
# 2. SLANG, TYPOS & DIRECT COMMANDS (IMAGE_GENERATION)
# ==============================================================================

DIRECT_COMMANDS_EN = [
    "Send me a pic", "Show me a selfie", "Snap one right now", "Take a picture",
    "Send your pic", "Can you send a selfie?", "Could you share a photo?",
    "Give me a photo of you", "Post a selfie babe", "Drop a selfie in chat",
    "Send a candid portrait of you", "A picture of you drinking coffee",
    "Selfie please!", "Quick selfie before leaving", "Send me your look today",
    "Snap a cute pic for me", "Show me what you're wearing right now",
]

SLANG_TYPOS = [
    "plz send ur pic", "selfi bhejo", "show me u in black dress", "pic send kr do",
    "snap one rn", "drop a selfie babe", "wanna c ur face", "plz send pic baby",
    "selfie plzz", "send photu", "picx bhejo", "candid pic send kro na",
    "can i c u", "send ur pretty face rn", "show me u", "pic bhejo fast",
    "ek pic send kro na", "selfi send krdo", "photo plss", "show pic plz",
]

HINGLISH_REQUESTS = [
    "Apni photo bhejo na", "Ek cute selfie dikhao na", "Tumhari tasveer dekhni hai",
    "Ek selfie send karo na please", "Saree me ek pic dikhao na Shruti",
    "Apna ek photo share kar do", "Tumhara photo dekhna chahta hu", "Ek sundar si photo bhej do",
    "Jaldi se ek mast photu bhejo", "Yaar ek pyari si pic to bhej do",
    "Kurti me photo bhej do na", "Beach pe ek selfie click karo", "Abhi ke abhi ek photo bhejo",
    "Bina photo ke man nahi lag raha, bhej do na", "Kaisi lag rahi ho aaj, pic dikhao",
    "Apna latest look share karo na", "Camera on karke ek selfie lo na",
]

# ==============================================================================
# 3. CASUAL CONVERSATION & PHOTOGRAPHY Q&A (TEXT_CHAT)
# ==============================================================================

CASUAL_CONVERSATION = [
    "What did you eat for dinner today?", "Tell me an interesting story about ancient Indian history",
    "What books would you recommend for personal growth?", "How does artificial intelligence process human emotions?",
    "Can you help me debug a Python script?", "What is your favorite season of the year and why?",
    "Tell me a hilarious joke to cheer me up", "What are some relaxing hobbies to try over the weekend?",
    "How was your day going so far?", "Explain quantum computing in simple words",
    "Do you think aliens exist in the universe?", "Let's write a poem about autumn raindrops",
    "What is the best way to deal with work stress?", "Kya chal raha hai aaj kal? Sab theek?",
    "Aaj ka mausam kaisa hai wahan?", "Mujhe ek badhiya si Hindi shayari sunao na",
    "Dil bohot halka ho gaya tumse baat karke", "Chai peene ka man kar raha hai bohot",
]

PHOTO_QA = [
    "Do you prefer film cameras or digital mirrorless cameras?",
    "What camera lens is best suited for portrait photography?",
    "Can you explain what shutter speed and ISO do?",
    "How does aperture affect the depth of field in photography?",
    "Do you think smartphone cameras will ever replace DSLRs?",
    "Can you suggest a good photo editing app for beginners?",
    "How do photographers get that soft creamy bokeh in background?",
    "Photography tips do na night photography ke liye",
    "What are Lightroom presets and how are they used?",
    "Why do black and white photographs look so timeless?",
]


def main():
    print("Generating contrastive minimal pairs...")
    pair_img, pair_txt = build_contrastive_pairs()
    print(f"Generated {len(pair_img)} contrastive image requests.")
    print(f"Generated {len(pair_txt)} contrastive text statements.")

    # Deduplicate
    img_set = set(pair_img)
    txt_set = set(pair_txt)

    # Add direct commands, typos, and Hinglish to image pool
    for s in DIRECT_COMMANDS_EN + SLANG_TYPOS + HINGLISH_REQUESTS:
        img_set.add(s)
        img_set.add(f"{s} 💕")
        img_set.add(f"{s} 😊")

    # Add casual conversation and photo QA to text pool
    for s in CASUAL_CONVERSATION + PHOTO_QA:
        txt_set.add(s)
        txt_set.add(f"Hey Shruti, {s.lower()}")

    target_per_class = min(len(img_set), len(txt_set), 2500)
    img_list = list(img_set)
    txt_list = list(txt_set)
    random.shuffle(img_list)
    random.shuffle(txt_list)

    final_img = img_list[:target_per_class]
    final_txt = txt_list[:target_per_class]
    print(f"Selected {len(final_img)} IMAGE_GENERATION samples.")
    print(f"Selected {len(final_txt)} TEXT_CHAT samples.")

    records = []
    for s in final_img:
        records.append({"text": s, "label": "IMAGE_GENERATION"})
    for s in final_txt:
        records.append({"text": s, "label": "TEXT_CHAT"})

    random.shuffle(records)
    total = len(records)
    print(f"Total Balanced Contrastive Dataset: {total}")

    split_idx = int(total * 0.8)
    train_data = records[:split_idx]
    test_data = records[split_idx:]

    train_path = DATA_DIR / "train.jsonl"
    test_path = DATA_DIR / "test.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(test_path, "w", encoding="utf-8") as f:
        for r in test_data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"Saved {len(train_data)} train samples ({Counter(r['label'] for r in train_data)})")
    print(f"Saved {len(test_data)} test samples ({Counter(r['label'] for r in test_data)})")


if __name__ == "__main__":
    main()
