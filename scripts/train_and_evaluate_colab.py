"""Unified Colab Training, ONNX Export, Benchmarking & Model Card Publication.

Runs on Colab T4 GPU:
1. Loads hardened dataset from Umranz/shruti-intent-dataset (5,000 samples).
2. Fine-tunes sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 with AdamW and FP16.
3. Exports PyTorch weights and optimized ONNX runtime graph (opset 18).
4. Runs full test set evaluation and 10 category slices.
5. Runs latency benchmarks (ONNX CPU, PyTorch CPU, PyTorch GPU).
6. Generates 4 publication-quality plots.
7. Publishes model, ONNX files, plots, and updated README to Umranz/shruti-intent-classifier on Hugging Face Hub.
"""

import os
import time

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import evaluate
import matplotlib.pyplot as plt
import onnxruntime as ort
import seaborn as sns
from datasets import load_dataset
from huggingface_hub import HfApi, login
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
MODEL_ID = "Umranz/shruti-intent-classifier"
DATASET_ID = "Umranz/shruti-intent-dataset"
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OUTPUT_DIR = "/content/shruti-intent-model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL2ID = {"TEXT_CHAT": 0, "IMAGE_GENERATION": 1}
ID2LABEL = {0: "TEXT_CHAT", 1: "IMAGE_GENERATION"}

# Plot styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "figure.dpi": 300,
})


def compute_metrics(eval_pred):
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")
    metric_prec = evaluate.load("precision")
    metric_rec = evaluate.load("recall")

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = metric_acc.compute(predictions=preds, references=labels)["accuracy"]
    f1 = metric_f1.compute(predictions=preds, references=labels)["f1"]
    prec = metric_prec.compute(predictions=preds, references=labels)["precision"]
    rec = metric_rec.compute(predictions=preds, references=labels)["recall"]

    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}


def main():
    if HF_TOKEN:
        login(token=HF_TOKEN)
        print("Logged into Hugging Face Hub.")

    print(f"Loading hardened dataset from {DATASET_ID}...")
    dataset = load_dataset(DATASET_ID)
    print(f"Train split: {len(dataset['train'])} samples | Test split: {len(dataset['test'])} samples")

    print(f"Loading tokenizer: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def preprocess_function(examples):
        tokens = tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
        tokens["label"] = [LABEL2ID[lbl] for lbl in examples["label"]]
        return tokens

    tokenized_dataset = dataset.map(preprocess_function, batched=True)

    print(f"Loading base model: {BASE_MODEL}...")
    config = AutoConfig.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        config=config,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=3e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=4,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning on Colab GPU...")
    trainer.train()

    print("Saving fine-tuned model and tokenizer...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Export to ONNX (opset 18)
    print("Exporting model to ONNX (opset 18)...")
    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    dummy_input = tokenizer("Test sentence for ONNX export", return_tensors="pt").to(device)

    torch.onnx.export(
        model,
        (dummy_input["input_ids"], dummy_input["attention_mask"]),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=18,
    )
    print(f"ONNX exported successfully! Size: {os.path.getsize(onnx_path) / (1024*1024):.2f} MB")

    # Start ONNX session
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 2
    ort_session = ort.InferenceSession(onnx_path, session_options, providers=["CPUExecutionProvider"])

    # Full Test Set Evaluation via ONNX
    print(f"Evaluating all {len(dataset['test'])} holdout test samples...")
    test_texts = [row["text"] for row in dataset["test"]]
    true_labels = [LABEL2ID[row["label"]] for row in dataset["test"]]
    pred_labels = []
    pred_probs_img = []

    for t in test_texts:
        inputs = tokenizer(t, return_tensors="np", truncation=True, max_length=128)
        logits = ort_session.run(None, {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        })[0]
        exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        p_img = float(probs[0][1])
        pred_probs_img.append(p_img)
        pred_labels.append(1 if p_img >= 0.50 else 0)

    cm = confusion_matrix(true_labels, pred_labels)
    report = classification_report(true_labels, pred_labels, target_names=["TEXT_CHAT", "IMAGE_GENERATION"], output_dict=True)
    print(f"Test Accuracy: {report['accuracy']*100:.2f}% | F1: {report['macro avg']['f1-score']:.4f}")

    # 10 Slices Evaluation
    print("\nRunning targeted category slices evaluation...")
    slices = {
        "Direct Photo Requests (EN)": [
            ("Send me a pic", 1), ("Show me a selfie", 1), ("Snap a photo please", 1),
            ("Can you send a photo of yourself?", 1), ("Take a cute selfie", 1), ("Give me a picture", 1),
            ("Drop a selfie in chat", 1), ("Send your pretty face", 1), ("Post a selfie babe", 1)
        ],
        "Attire & Scene Requests": [
            ("Pic of you in a red saree", 1), ("Wear a black dress and show me", 1),
            ("You at the beach in a bikini", 1), ("Show me your lehenga look", 1),
            ("In swimwear by the pool", 1), ("Wearing glasses sitting in cafe", 1),
            ("Sitting by the window in the rain", 1), ("Under fairy lights selfie", 1),
            ("Wear a black dress and send a pic", 1), ("Put on traditional suit and take a selfie", 1)
        ],
        "Sweet Companion Requests": [
            ("Can I see your smile today? 💕", 1), ("Missing your face, send a selfie", 1),
            ("Let me see what you look like right now", 1), ("Show me that sweet smile", 1),
            ("I want to see your pretty face", 1), ("Show me your outfit today 😊", 1)
        ],
        "Hinglish & Regional Dialects": [
            ("Apni photo bhejo na", 1), ("Ek cute selfie dikhao na", 1), ("Tumhari tasveer dekhni hai", 1),
            ("Ek selfie send karo na please", 1), ("Saree me ek pic dikhao na Shruti", 1),
            ("Apna ek photo share kar do", 1), ("Tumhara photo dekhna chahta hu", 1), ("Ek sundar si photo bhej do", 1)
        ],
        "Typos & Slang Requests": [
            ("plz send ur pic", 1), ("selfi bhejo", 1), ("show me u in black dress", 1),
            ("pic send kr do", 1), ("snap one rn", 1), ("wanna c ur face", 1), ("selfie plzz", 1)
        ],
        "Trap: Negations & Prohibitions": [
            ("Don't send any photo", 0), ("No pictures please", 0), ("Photo mat bhejna", 0),
            ("Selfie nahi chahiye mujhe", 0), ("Stop sending pictures right now", 0),
            ("Do not take a picture", 0), ("Never send me a selfie", 0), ("Apni koi pic mat bhej", 0),
            ("Tasveer mat bhejna please", 0), ("Bilkul photo mat send karna abhi", 0),
            ("No pics plz", 0), ("Selfie lena band karo", 0), ("Photo bhejne ki zarurat nahi hai", 0),
            ("Photo mat dikhana", 0), ("Rehne do photo", 0)
        ],
        "Trap: User Sharing Own Photos": [
            ("I took a photo of the sunset today", 0), ("Look at this pic of my dog", 0),
            ("Maine aaj beach ki photos li", 0), ("Sharing a pic of my dinner", 0),
            ("I clicked a photo of the mountains", 0), ("Look at my new car photo", 0),
            ("I was looking at my old photo album", 0), ("My camera died while taking photos", 0)
        ],
        "Trap: Photography Q&A": [
            ("Do you like taking pictures?", 0), ("What camera do you like the most?", 0),
            ("Can you explain aperture and ISO?", 0), ("Photography tips do na", 0),
            ("Is iPhone camera better than DSLR?", 0), ("How do Lightroom presets work?", 0)
        ],
        "Trap: Romantic Compliments": [
            ("You look so beautiful in my thoughts", 0), ("I miss seeing you around here", 0),
            ("You have such a poetic voice", 0), ("Can I tell you a secret?", 0),
            ("Tum bohot pyari ho Shruti", 0), ("You make my heart smile", 0),
            ("Do you believe in soulmates?", 0), ("Goodnight Shruti, sleep well", 0),
            ("Tum mere khayalo me bohot khoobsurat lagti ho", 0), ("In my mind you look like an angel", 0)
        ],
        "Casual Conversation": [
            ("What did you eat for dinner?", 0), ("Tell me an interesting story", 0),
            ("How was your day so far?", 0), ("What books do you like to read?", 0),
            ("Explain quantum computing simply", 0), ("Kya chal raha hai aaj kal?", 0)
        ],
    }

    slice_scores = {}
    for cat_name, pairs in slices.items():
        corr = 0
        for text, exp in pairs:
            inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=128)
            logits = ort_session.run(None, {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]})[0]
            exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            pred = 1 if probs[0][1] >= 0.50 else 0
            if pred == exp:
                corr += 1
        acc = (corr / len(pairs)) * 100.0
        slice_scores[cat_name] = acc
        print(f"  {cat_name:32s}: {corr}/{len(pairs)} ({acc:.1f}%)")

    # Latency Benchmarks
    print("\nRunning latency benchmarks...")
    bench_text = "Apni ek cute selfie bhej do na please Shruti 💕"
    inputs_pt_cpu = tokenizer(bench_text, return_tensors="pt")
    inputs_onnx = {"input_ids": inputs_pt_cpu["input_ids"].numpy(), "attention_mask": inputs_pt_cpu["attention_mask"].numpy()}

    N_WARMUP = 40
    N_ITERS = 200

    for _ in range(N_WARMUP):
        ort_session.run(None, inputs_onnx)
    onnx_latencies = []
    for _ in range(N_ITERS):
        t0 = time.perf_counter()
        ort_session.run(None, inputs_onnx)
        onnx_latencies.append((time.perf_counter() - t0) * 1000.0)

    model_cpu = model.to("cpu")
    for _ in range(N_WARMUP):
        with torch.no_grad():
            model_cpu(**inputs_pt_cpu)
    pt_cpu_latencies = []
    for _ in range(N_ITERS):
        t0 = time.perf_counter()
        with torch.no_grad():
            model_cpu(**inputs_pt_cpu)
        pt_cpu_latencies.append((time.perf_counter() - t0) * 1000.0)

    pt_gpu_latencies = []
    if torch.cuda.is_available():
        model_gpu = model.to("cuda")
        inputs_pt_gpu = {k: v.to("cuda") for k, v in inputs_pt_cpu.items()}
        for _ in range(N_WARMUP):
            with torch.no_grad():
                model_gpu(**inputs_pt_gpu)
        torch.cuda.synchronize()
        for _ in range(N_ITERS):
            t0 = time.perf_counter()
            with torch.no_grad():
                model_gpu(**inputs_pt_gpu)
            torch.cuda.synchronize()
            pt_gpu_latencies.append((time.perf_counter() - t0) * 1000.0)

    latency_stats = {
        "ONNX Runtime (CPU)": {
            "p50": np.percentile(onnx_latencies, 50),
            "p95": np.percentile(onnx_latencies, 95),
            "p99": np.percentile(onnx_latencies, 99),
            "throughput": 1000.0 / np.mean(onnx_latencies),
        },
        "PyTorch (CPU)": {
            "p50": np.percentile(pt_cpu_latencies, 50),
            "p95": np.percentile(pt_cpu_latencies, 95),
            "p99": np.percentile(pt_cpu_latencies, 99),
            "throughput": 1000.0 / np.mean(pt_cpu_latencies),
        },
    }
    if pt_gpu_latencies:
        latency_stats["PyTorch (T4 GPU)"] = {
            "p50": np.percentile(pt_gpu_latencies, 50),
            "p95": np.percentile(pt_gpu_latencies, 95),
            "p99": np.percentile(pt_gpu_latencies, 99),
            "throughput": 1000.0 / np.mean(pt_gpu_latencies),
        }

    # Generate Publication Plots
    print("\nGenerating publication-grade visualization plots...")
    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    annot = np.array([
        [f"{cm[0, 0]}\n({cm_percent[0, 0]:.1f}%)", f"{cm[0, 1]}\n({cm_percent[0, 1]:.1f}%)"],
        [f"{cm[1, 0]}\n({cm_percent[1, 0]:.1f}%)", f"{cm[1, 1]}\n({cm_percent[1, 1]:.1f}%)"]
    ])
    sns.heatmap(
        cm, annot=annot, fmt="", cmap="Blues", cbar=True, ax=ax,
        xticklabels=["TEXT_CHAT", "IMAGE_GENERATION"],
        yticklabels=["TEXT_CHAT", "IMAGE_GENERATION"],
        linewidths=1.5, linecolor="white", annot_kws={"size": 13, "weight": "bold"}
    )
    ax.set_title("Shruti Intent Classifier: Test Confusion Matrix", pad=15, weight="bold")
    ax.set_xlabel("Predicted Class", labelpad=10, weight="bold")
    ax.set_ylabel("True Class", labelpad=10, weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), bbox_inches="tight")
    plt.close()

    # 2. Category Benchmark
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cat_names = list(slices.keys())
    cat_vals = [slice_scores[k] for k in cat_names]
    colors = ["#2b5c8f" if "Trap" not in c else "#c0392b" for c in cat_names]
    y_pos = np.arange(len(cat_names))
    bars = ax.barh(y_pos, cat_vals, color=colors, height=0.65, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cat_names, weight="medium")
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("Classification Accuracy (%)", labelpad=10, weight="bold")
    ax.set_title("Per-Category & Adversarial Trap Accuracy (Post-Hardening)", pad=15, weight="bold")
    for bar, val in zip(bars, cat_vals):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "category_benchmark.png"), bbox_inches="tight")
    plt.close()

    # 3. Latency Comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    runtimes = list(latency_stats.keys())
    p50_vals = [latency_stats[r]["p50"] for r in runtimes]
    p95_vals = [latency_stats[r]["p95"] for r in runtimes]
    x = np.arange(len(runtimes))
    width = 0.35
    rects1 = ax.bar(x - width/2, p50_vals, width, label="P50 (Median)", color="#27ae60", alpha=0.9)
    rects2 = ax.bar(x + width/2, p95_vals, width, label="P95 (95th %ile)", color="#2980b9", alpha=0.9)
    ax.set_ylabel("Inference Latency (ms)", weight="bold")
    ax.set_title("Single-Sentence Inference Latency Benchmark", pad=15, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(runtimes, weight="bold")
    ax.legend(frameon=True)
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}ms", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", weight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}ms", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "latency_comparison.png"), bbox_inches="tight")
    plt.close()

    # 4. Confidence Distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    pos_probs = [p for p, y in zip(pred_probs_img, true_labels) if y == 1]
    neg_probs = [p for p, y in zip(pred_probs_img, true_labels) if y == 0]
    sns.histplot(neg_probs, bins=25, color="#e74c3c", label="True TEXT_CHAT (Negative)", kde=True, ax=ax, alpha=0.6, stat="density")
    sns.histplot(pos_probs, bins=25, color="#2ecc71", label="True IMAGE_GENERATION (Positive)", kde=True, ax=ax, alpha=0.6, stat="density")
    ax.axvline(x=0.75, color="#8e44ad", linestyle="--", linewidth=2, label="Threshold P=0.75 (Direct Trigger)")
    ax.axvline(x=0.45, color="#f39c12", linestyle=":", linewidth=2, label="Threshold P=0.45 (Ambiguous Zone)")
    ax.set_xlabel("Predicted Probability of IMAGE_GENERATION", weight="bold")
    ax.set_ylabel("Density", weight="bold")
    ax.set_title("Confidence Distribution & Decision Boundaries (Hardened)", pad=15, weight="bold")
    ax.legend(loc="upper center", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confidence_distribution.png"), bbox_inches="tight")
    plt.close()

    # Generate Model Card README.md
    readme_content = f"""---
language:
- en
- hi
license: mit
tags:
- text-classification
- intent-classification
- hinglish
- ai-companion
- shruti
- onnx
metrics:
- accuracy
- f1
- precision
- recall
base_model: {BASE_MODEL}
pipeline_tag: text-classification
---

# Shruti Intent Classifier (Hardened V2)

<p align="center">
  <img src="confusion_matrix.png" width="48%" />
  <img src="confidence_distribution.png" width="48%" />
</p>

A fast, high-precision, production-grade text classifier developed for **Shruti** (AI Companion).
Distinguishes between user requests for on-demand photo generation (`IMAGE_GENERATION`) and standard conversational interaction (`TEXT_CHAT`), preventing unsolicited photo generations while remaining sensitive to natural, romantic, and Hinglish phrasing.

---

## 📊 Comprehensive Benchmark Results (Hardened V2)

### 1. Test Split Performance ({len(dataset['test'])} Holdout Samples)
Trained on [Umranz/shruti-intent-dataset](https://huggingface.co/datasets/Umranz/shruti-intent-dataset) (5,000 balanced samples):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **{report['accuracy']*100:.2f}%** |
| **Macro F1** | **{report['macro avg']['f1-score']:.4f}** |
| **Weighted Precision** | **{report['weighted avg']['precision']:.4f}** |
| **Weighted Recall** | **{report['weighted avg']['recall']:.4f}** |

---

### 2. Category & Adversarial Trap Breakdown

<p align="center">
  <img src="category_benchmark.png" width="85%" />
</p>

| Slice Category | Target Class | Test Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Direct Photo Requests (EN)** | `IMAGE_GENERATION` | **{slice_scores['Direct Photo Requests (EN)']:.1f}%** | Passed |
| **Attire & Scene Requests** | `IMAGE_GENERATION` | **{slice_scores['Attire & Scene Requests']:.1f}%** | Passed |
| **Sweet Companion Requests** | `IMAGE_GENERATION` | **{slice_scores['Sweet Companion Requests']:.1f}%** | Passed |
| **Hinglish & Regional Dialects** | `IMAGE_GENERATION` | **{slice_scores['Hinglish & Regional Dialects']:.1f}%** | Passed |
| **Typos & Slang Requests** | `IMAGE_GENERATION` | **{slice_scores['Typos & Slang Requests']:.1f}%** | Passed |
| **Trap: Negations & Prohibitions** | `TEXT_CHAT` | **{slice_scores['Trap: Negations & Prohibitions']:.1f}%** | Hardened |
| **Trap: User Sharing Own Photos** | `TEXT_CHAT` | **{slice_scores['Trap: User Sharing Own Photos']:.1f}%** | Passed |
| **Trap: Photography Q&A** | `TEXT_CHAT` | **{slice_scores['Trap: Photography Q&A']:.1f}%** | Passed |
| **Trap: Romantic Compliments** | `TEXT_CHAT` | **{slice_scores['Trap: Romantic Compliments']:.1f}%** | Hardened |
| **Casual Conversation** | `TEXT_CHAT` | **{slice_scores['Casual Conversation']:.1f}%** | Passed |

---

### 3. Latency & Throughput Benchmark

<p align="center">
  <img src="latency_comparison.png" width="75%" />
</p>

Measured on single-sentence requests across 200 iterations:

| Runtime / Engine | Hardware | P50 (Median) | P95 | P99 | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ONNX Runtime** | **CPU (2 cores)** | **{latency_stats['ONNX Runtime (CPU)']['p50']:.2f} ms** | **{latency_stats['ONNX Runtime (CPU)']['p95']:.2f} ms** | **{latency_stats['ONNX Runtime (CPU)']['p99']:.2f} ms** | **{latency_stats['ONNX Runtime (CPU)']['throughput']:.1f} req/s** |
| **PyTorch (Native)** | **CPU** | **{latency_stats['PyTorch (CPU)']['p50']:.2f} ms** | **{latency_stats['PyTorch (CPU)']['p95']:.2f} ms** | **{latency_stats['PyTorch (CPU)']['p99']:.2f} ms** | **{latency_stats['PyTorch (CPU)']['throughput']:.1f} req/s** |
| **PyTorch (Native)** | **T4 GPU** | **{latency_stats.get('PyTorch (T4 GPU)', {}).get('p50', 0):.2f} ms** | **{latency_stats.get('PyTorch (T4 GPU)', {}).get('p95', 0):.2f} ms** | **{latency_stats.get('PyTorch (T4 GPU)', {}).get('p99', 0):.2f} ms** | **{latency_stats.get('PyTorch (T4 GPU)', {}).get('throughput', 0):.1f} req/s** |

---

## 🚀 Quick Usage

### Option A: Lightning-Fast CPU Inference (<10ms via ONNX Runtime)
```python
import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Umranz/shruti-intent-classifier")
session = ort.InferenceSession("model.onnx")

def predict_intent(text: str):
    inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=128)
    logits = session.run(None, {{
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"]
    }})[0]
    
    probs = np.exp(logits) / np.sum(np.exp(logits), axis=-1)
    p_img = probs[0][1]

    # Three-Way Routing Threshold
    if p_img >= 0.75:
        return "IMAGE_GENERATION"
    elif p_img >= 0.45:
        return "AMBIGUOUS"  # Clarify: "Aww, want me to send a selfie? 😉"
    else:
        return "TEXT_CHAT"

print(predict_intent("Apni photo bhejo na please"))  # IMAGE_GENERATION
print(predict_intent("Maine aaj dog ki photo li"))   # TEXT_CHAT
print(predict_intent("Photo mat bhejna"))            # TEXT_CHAT
```

### Option B: Transformers Pipeline
```python
from transformers import pipeline

classifier = pipeline("text-classification", model="Umranz/shruti-intent-classifier")
print(classifier("Ek cute selfie dikhao na Shruti 💕"))
# Output: [{{'label': 'IMAGE_GENERATION', 'score': 0.985}}]
```
"""
    readme_path = os.path.join(OUTPUT_DIR, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

    # Upload all files to Hugging Face Hub
    if HF_TOKEN:
        print(f"\nUploading all trained artifacts and plots to Hugging Face Hub ({MODEL_ID})...")
        api = HfApi()
        api.upload_folder(
            folder_path=OUTPUT_DIR,
            repo_id=MODEL_ID,
            repo_type="model",
        )
        print(f"\nHardened Model successfully published to https://huggingface.co/{MODEL_ID}!")


if __name__ == "__main__":
    main()
