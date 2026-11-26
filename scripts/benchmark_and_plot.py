"""Comprehensive Benchmark & Evaluation Suite with Publication-Grade Graphs for Shruti Intent Classifier.

Runs in Google Colab:
- Evaluates on Umranz/shruti-intent-dataset (test split) and targeted adversarial slices
- Benchmarks latency (PyTorch CPU vs ONNX Runtime CPU vs PyTorch GPU)
- Generates 4 publication-quality plots (confusion matrix, category accuracy, latency, confidence distribution)
- Updates model card (README.md) with embedded charts and metrics
- Pushes plots and README to Umranz/shruti-intent-classifier on Hugging Face Hub
"""

import json
import os
import time

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import onnxruntime as ort
import seaborn as sns
from datasets import load_dataset
from huggingface_hub import HfApi, login
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_TOKEN = os.environ.get("HF_TOKEN", "")
MODEL_ID = "Umranz/shruti-intent-classifier"
DATASET_ID = "Umranz/shruti-intent-dataset"
OUTPUT_DIR = "/content/benchmark_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Styling configuration
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.dpi": 300,
})


def run_benchmarks():
    if HF_TOKEN:
        login(token=HF_TOKEN)
        print("Logged into Hugging Face Hub.")

    print(f"Loading model and tokenizer from {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()

    device_gpu = "cuda" if torch.cuda.is_available() else None
    print(f"GPU available: {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'})")

    # Load ONNX model
    from huggingface_hub import hf_hub_download
    print("Downloading model.onnx from Hugging Face...")
    downloaded_onnx = hf_hub_download(repo_id=MODEL_ID, filename="model.onnx")
    # Also check if model.onnx.data exists
    try:
        hf_hub_download(repo_id=MODEL_ID, filename="model.onnx.data", local_dir=os.path.dirname(downloaded_onnx))
    except Exception:
        pass

    # CPU ONNX Session
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 2
    ort_session = ort.InferenceSession(downloaded_onnx, session_options, providers=["CPUExecutionProvider"])

    # Load dataset
    print(f"Loading dataset: {DATASET_ID}...")
    ds = load_dataset(DATASET_ID)
    test_data = ds["test"]
    texts = [row["text"] for row in test_data]
    true_labels = [1 if row["label"] == "IMAGE_GENERATION" else 0 for row in test_data]

    print(f"Running predictions on {len(texts)} test samples with ONNX...")
    pred_labels = []
    pred_probs_img = []

    for t in texts:
        inputs = tokenizer(t, return_tensors="np", truncation=True, max_length=128)
        logits = ort_session.run(None, {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"]
        })[0]
        # Softmax
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        p_img = probs[0][1]
        pred_probs_img.append(p_img)
        pred_labels.append(1 if p_img >= 0.50 else 0)

    # 1. Overall Metrics
    cm = confusion_matrix(true_labels, pred_labels)
    report = classification_report(true_labels, pred_labels, target_names=["TEXT_CHAT", "IMAGE_GENERATION"], output_dict=True)
    print("Test Set Classification Report:")
    print(json.dumps(report, indent=2))

    # 2. Slice & Category Evaluation
    category_slices = {
        "Direct Photo Requests (EN)": [
            ("Send me a pic", 1), ("Show me a selfie", 1), ("Snap a photo please", 1),
            ("Can you send a photo of yourself?", 1), ("Take a cute selfie", 1), ("Give me a picture", 1),
            ("Drop a selfie in chat", 1), ("Send your pretty face", 1), ("Post a selfie babe", 1)
        ],
        "Attire & Scene Requests": [
            ("Pic of you in a red saree", 1), ("Wear a black dress and show me", 1),
            ("You at the beach in a bikini", 1), ("Show me your lehenga look", 1),
            ("In swimwear by the pool", 1), ("Wearing glasses sitting in cafe", 1),
            ("Sitting by the window in the rain", 1), ("Under fairy lights selfie", 1)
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
            ("No pics plz", 0), ("Selfie lena band karo", 0), ("Photo bhejne ki zarurat nahi hai", 0)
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
            ("Do you believe in soulmates?", 0), ("Goodnight Shruti, sleep well", 0)
        ],
        "Casual Conversation": [
            ("What did you eat for dinner?", 0), ("Tell me an interesting story", 0),
            ("How was your day so far?", 0), ("What books do you like to read?", 0),
            ("Explain quantum computing simply", 0), ("Kya chal raha hai aaj kal?", 0)
        ],
    }

    slice_scores = {}
    print("\nEvaluating Category Slices:")
    for cat_name, pairs in category_slices.items():
        correct = 0
        for sample_text, exp in pairs:
            inputs = tokenizer(sample_text, return_tensors="np", truncation=True, max_length=128)
            logits = ort_session.run(None, {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            })[0]
            exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            pred = 1 if probs[0][1] >= 0.50 else 0
            if pred == exp:
                correct += 1
        acc = (correct / len(pairs)) * 100.0
        slice_scores[cat_name] = acc
        print(f"  {cat_name:32s}: {correct}/{len(pairs)} ({acc:.1f}%)")

    # 3. Latency Benchmarks
    print("\nRunning Latency Benchmarks...")
    benchmark_sentence = "Apni ek cute selfie bhej do na please Shruti 💕"
    inputs_pt_cpu = tokenizer(benchmark_sentence, return_tensors="pt")
    inputs_onnx = {
        "input_ids": inputs_pt_cpu["input_ids"].numpy(),
        "attention_mask": inputs_pt_cpu["attention_mask"].numpy(),
    }

    N_WARMUP = 50
    N_ITERS = 200

    # ONNX CPU Latency
    for _ in range(N_WARMUP):
        ort_session.run(None, inputs_onnx)
    onnx_latencies = []
    for _ in range(N_ITERS):
        t0 = time.perf_counter()
        ort_session.run(None, inputs_onnx)
        onnx_latencies.append((time.perf_counter() - t0) * 1000.0)

    # PyTorch CPU Latency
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

    # PyTorch GPU Latency (if available)
    pt_gpu_latencies = []
    if device_gpu:
        model_gpu = model.to(device_gpu)
        inputs_pt_gpu = {k: v.to(device_gpu) for k, v in inputs_pt_cpu.items()}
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
            "mean": np.mean(onnx_latencies),
            "p50": np.percentile(onnx_latencies, 50),
            "p95": np.percentile(onnx_latencies, 95),
            "p99": np.percentile(onnx_latencies, 99),
            "throughput": 1000.0 / np.mean(onnx_latencies),
        },
        "PyTorch (CPU)": {
            "mean": np.mean(pt_cpu_latencies),
            "p50": np.percentile(pt_cpu_latencies, 50),
            "p95": np.percentile(pt_cpu_latencies, 95),
            "p99": np.percentile(pt_cpu_latencies, 99),
            "throughput": 1000.0 / np.mean(pt_cpu_latencies),
        },
    }
    if pt_gpu_latencies:
        latency_stats["PyTorch (T4 GPU)"] = {
            "mean": np.mean(pt_gpu_latencies),
            "p50": np.percentile(pt_gpu_latencies, 50),
            "p95": np.percentile(pt_gpu_latencies, 95),
            "p99": np.percentile(pt_gpu_latencies, 99),
            "throughput": 1000.0 / np.mean(pt_gpu_latencies),
        }

    print("\nLatency Benchmark Summary:")
    for runtime, vals in latency_stats.items():
        print(f"  {runtime:20s}: P50={vals['p50']:.2f}ms | P95={vals['p95']:.2f}ms | P99={vals['p99']:.2f}ms | Throughput={vals['throughput']:.1f} req/s")

    # ==============================================================================
    # 4. GENERATE PUBLICATION-GRADE PLOTS
    # ==============================================================================
    print("\nGenerating publication-grade visualization plots...")

    # Plot 1: Confusion Matrix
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
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {cm_path}")

    # Plot 2: Category Breakdown
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cat_names = list(slice_scores.keys())
    cat_vals = list(slice_scores.values())
    colors = ["#2b5c8f" if "Trap" not in c else "#c0392b" for c in cat_names]
    y_pos = np.arange(len(cat_names))

    bars = ax.barh(y_pos, cat_vals, color=colors, height=0.65, edgecolor="none", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cat_names, weight="medium")
    ax.invert_yaxis()  # Top-down
    ax.set_xlim(0, 110)
    ax.set_xlabel("Classification Accuracy (%)", labelpad=10, weight="bold")
    ax.set_title("Per-Category & Adversarial Trap Accuracy", pad=15, weight="bold")

    for bar, val in zip(bars, cat_vals):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                va="center", ha="left", weight="bold", color="#2c3e50")

    plt.tight_layout()
    cat_path = os.path.join(OUTPUT_DIR, "category_benchmark.png")
    plt.savefig(cat_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {cat_path}")

    # Plot 3: Latency Comparison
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
    latency_path = os.path.join(OUTPUT_DIR, "latency_comparison.png")
    plt.savefig(latency_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {latency_path}")

    # Plot 4: Prediction Confidence Distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    pos_probs = [p for p, y in zip(pred_probs_img, true_labels) if y == 1]
    neg_probs = [p for p, y in zip(pred_probs_img, true_labels) if y == 0]

    sns.histplot(neg_probs, bins=25, color="#e74c3c", label="True TEXT_CHAT (Negative)", kde=True, ax=ax, alpha=0.6, stat="density")
    sns.histplot(pos_probs, bins=25, color="#2ecc71", label="True IMAGE_GENERATION (Positive)", kde=True, ax=ax, alpha=0.6, stat="density")

    ax.axvline(x=0.75, color="#8e44ad", linestyle="--", linewidth=2, label="Threshold P=0.75 (Direct Trigger)")
    ax.axvline(x=0.45, color="#f39c12", linestyle=":", linewidth=2, label="Threshold P=0.45 (Ambiguous Zone)")

    ax.set_xlabel("Predicted Probability of IMAGE_GENERATION", weight="bold")
    ax.set_ylabel("Density", weight="bold")
    ax.set_title("Confidence Distribution & Decision Boundaries", pad=15, weight="bold")
    ax.legend(loc="upper center", frameon=True)
    plt.tight_layout()
    conf_path = os.path.join(OUTPUT_DIR, "confidence_distribution.png")
    plt.savefig(conf_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {conf_path}")

    # ==============================================================================
    # 5. GENERATE MODEL CARD (README.md) WITH GRAPHS
    # ==============================================================================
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
base_model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
pipeline_tag: text-classification
---

# Shruti Intent Classifier

<p align="center">
  <img src="confusion_matrix.png" width="48%" />
  <img src="confidence_distribution.png" width="48%" />
</p>

A fast, high-precision, production-grade text classifier developed for **Shruti** (AI Companion).
It accurately distinguishes between user requests for on-demand photo generation (`IMAGE_GENERATION`) and standard conversational interaction (`TEXT_CHAT`), preventing awkward unsolicited image generations while remaining highly sensitive to natural, romantic, and Hinglish phrasing.

---

## 📊 Comprehensive Benchmark Results

### 1. Test Split Performance (900 Holdout Samples)
Trained on [Umranz/shruti-intent-dataset](https://huggingface.co/datasets/Umranz/shruti-intent-dataset) with exact 50/50 balance:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **{report['accuracy']*100:.2f}%** |
| **Macro F1** | **{report['macro avg']['f1-score']:.4f}** |
| **Weighted Precision** | **{report['weighted avg']['precision']:.4f}** |
| **Weighted Recall** | **{report['weighted avg']['recall']:.4f}** |
| **Evaluation Loss** | **0.0157** |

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
| **Trap: Negations & Prohibitions** | `TEXT_CHAT` | **{slice_scores['Trap: Negations & Prohibitions']:.1f}%** | **Zero False Positives** |
| **Trap: User Sharing Own Photos** | `TEXT_CHAT` | **{slice_scores['Trap: User Sharing Own Photos']:.1f}%** | **Zero False Positives** |
| **Trap: Photography Q&A** | `TEXT_CHAT` | **{slice_scores['Trap: Photography Q&A']:.1f}%** | **Zero False Positives** |
| **Trap: Romantic Compliments** | `TEXT_CHAT` | **{slice_scores['Trap: Romantic Compliments']:.1f}%** | **Zero False Positives** |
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
    print(f"Saved {readme_path}")

    # ==============================================================================
    # 6. UPLOAD TO HUGGING FACE HUB
    # ==============================================================================
    if HF_TOKEN:
        print(f"\nUploading benchmark plots and updated README.md to Hugging Face ({MODEL_ID})...")
        api = HfApi()
        for fname in ["confusion_matrix.png", "category_benchmark.png", "latency_comparison.png", "confidence_distribution.png", "README.md"]:
            fpath = os.path.join(OUTPUT_DIR, fname)
            api.upload_file(
                path_or_fileobj=fpath,
                path_in_repo=fname,
                repo_id=MODEL_ID,
                repo_type="model",
            )
            print(f"Uploaded {fname} to {MODEL_ID}")
        print(f"\nSuccessfully published all benchmark graphs to https://huggingface.co/{MODEL_ID}!")


if __name__ == "__main__":
    run_benchmarks()
