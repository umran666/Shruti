"""Colab Remote Training Script for Shruti Intent Classifier.

Trains sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 on Umranz/shruti-intent-dataset,
exports PyTorch & ONNX models, and pushes everything to Umranz/shruti-intent-classifier on Hugging Face Hub.
"""

import os

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, login
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
DATASET_ID = "Umranz/shruti-intent-dataset"
MODEL_ID = "Umranz/shruti-intent-classifier"
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OUTPUT_DIR = "/content/shruti-intent-model"

LABEL2ID = {"TEXT_CHAT": 0, "IMAGE_GENERATION": 1}
ID2LABEL = {0: "TEXT_CHAT", 1: "IMAGE_GENERATION"}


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
        print("Logged into Hugging Face Hub successfully.")

    print(f"Loading dataset: {DATASET_ID}...")
    dataset = load_dataset(DATASET_ID)
    print(f"Train split: {len(dataset['train'])} samples, Test split: {len(dataset['test'])} samples")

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
        logging_steps=20,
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

    print("Starting fine-tuning on Colab...")
    trainer.train()

    print("Evaluating best model on test set...")
    eval_results = trainer.evaluate()
    print("Test Evaluation Results:")
    for k, v in eval_results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Adversarial Sanity Checks
    print("\nRunning adversarial verification suite...")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    adversarial_tests = [
        ("Maine aaj apne dog ki photo li", "TEXT_CHAT"),
        ("I took a photo of the sunset today", "TEXT_CHAT"),
        ("Do you like photography?", "TEXT_CHAT"),
        ("Photo mat bhejna please", "TEXT_CHAT"),
        ("Don't send any photo", "TEXT_CHAT"),
        ("No pictures please", "TEXT_CHAT"),
        ("You look so beautiful in my thoughts", "TEXT_CHAT"),
        ("Apni photo bhejo na please", "IMAGE_GENERATION"),
        ("Wear a red saree and send a pic", "IMAGE_GENERATION"),
        ("Ek cute selfie dikhao na Shruti", "IMAGE_GENERATION"),
        ("Can I see you at the beach in a bikini?", "IMAGE_GENERATION"),
        ("Plz send ur pic babe", "IMAGE_GENERATION"),
        ("Tumhari tasveer dekhni hai", "IMAGE_GENERATION"),
    ]

    correct = 0
    softmax = torch.nn.Softmax(dim=-1)
    for text, expected in adversarial_tests:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = softmax(outputs.logits)[0].cpu().numpy()
            pred_id = int(np.argmax(probs))
            pred_label = ID2LABEL[pred_id]
            p_img = probs[1]
            p_txt = probs[0]
            status = "PASS" if pred_label == expected else "FAIL"
            if status == "PASS":
                correct += 1
            print(f"  [{status}] '{text}' -> {pred_label} (P(IMG)={p_img:.3f}, P(TXT)={p_txt:.3f}) [Exp: {expected}]")

    print(f"Adversarial Score: {correct}/{len(adversarial_tests)} passed ({correct/len(adversarial_tests)*100:.1f}%)")

    # Save PyTorch Model & Tokenizer
    print(f"\nSaving PyTorch model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Export to ONNX
    print("Exporting model to ONNX format...")
    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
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
        opset_version=14,
    )
    print(f"ONNX model exported to {onnx_path} (Size: {os.path.getsize(onnx_path) / (1024*1024):.2f} MB)")

    # Verify ONNX Runtime
    import onnxruntime as ort
    ort_session = ort.InferenceSession(onnx_path)
    ort_inputs = {
        "input_ids": dummy_input["input_ids"].cpu().numpy(),
        "attention_mask": dummy_input["attention_mask"].cpu().numpy(),
    }
    ort_outs = ort_session.run(None, ort_inputs)
    print("ONNX Runtime verification passed! Output shape:", ort_outs[0].shape)

    # Create model README
    model_readme = f"""---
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
---

# Shruti Intent Classifier

Fast, high-precision intent classifier for **Shruti** (AI Companion).
Distinguishes between user requests for on-demand image/selfie generation (`IMAGE_GENERATION`) and standard conversational text (`TEXT_CHAT`).

## Model Details
- **Architecture**: Fine-tuned `{BASE_MODEL}` with classification head.
- **Classes**:
  - `0`: `TEXT_CHAT`
  - `1`: `IMAGE_GENERATION`
- **Formats Available**:
  - Standard PyTorch / SafeTensors (`model.safetensors`)
  - Optimized ONNX Runtime (`model.onnx`) for <10ms CPU inference

## Performance on Evaluation Set:
- **Accuracy**: {eval_results.get('eval_accuracy', 0):.4f}
- **F1 Score**: {eval_results.get('eval_f1', 0):.4f}
- **Precision**: {eval_results.get('eval_precision', 0):.4f}
- **Recall**: {eval_results.get('eval_recall', 0):.4f}
"""
    with open(os.path.join(OUTPUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_readme)

    # Push to Hugging Face Hub
    if HF_TOKEN:
        print(f"Pushing model artifacts to Hugging Face Hub ({MODEL_ID})...")
        api = HfApi()
        api.upload_folder(
            folder_path=OUTPUT_DIR,
            repo_id=MODEL_ID,
            repo_type="model",
        )
        print(f"Model successfully published to https://huggingface.co/{MODEL_ID}!")


if __name__ == "__main__":
    main()
