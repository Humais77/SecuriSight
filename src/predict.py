
from pathlib import Path
import argparse

import torch
from PIL import Image, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
)

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL = ROOT / "outputs" / "vit-real-vs-ai-v2"
BATCH_OUTPUT = ROOT / "outputs" / "vit-real-vs-ai-batched"


def find_latest_model():
    """Find the best_model directory from the latest available batch."""

    if BATCH_OUTPUT.exists():
        batch_dirs = sorted(
            BATCH_OUTPUT.glob("batch_*"),
            key=lambda p: int(p.name.split("_")[-1]),
        )

        for batch_dir in reversed(batch_dirs):
            candidate = batch_dir / "best_model"

            if candidate.exists() and (
                candidate / "config.json"
            ).exists():
                return candidate

    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL

    raise FileNotFoundError(
        "No trained model found. Complete at least one training batch."
    )


def predict(image_path, model, processor, device):
    """Predict whether an image is REAL or AI_GENERATED."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt",
        )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    predicted_index = int(probabilities.argmax().item())

    id2label = model.config.id2label

    label = id2label.get(
        str(predicted_index),
        id2label.get(
            predicted_index,
            f"CLASS_{predicted_index}",
        ),
    )

    confidence = float(
        probabilities[predicted_index].item()
    )

    all_probabilities = {}

    for index, probability in enumerate(probabilities):
        class_name = id2label.get(
            str(index),
            id2label.get(index, f"CLASS_{index}"),
        )

        all_probabilities[class_name] = float(
            probability.item()
        )

    return label, confidence, all_probabilities


def main():
    parser = argparse.ArgumentParser(
        description="SecuriSight ViT image prediction"
    )

    parser.add_argument(
        "image",
        help="Path to the image you want to test",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Optional path to a specific trained model",
    )

    args = parser.parse_args()

    image_path = Path(args.image).expanduser()

    if not image_path.is_absolute():
        image_path = (Path.cwd() / image_path).resolve()

    if args.model:
        model_path = Path(args.model).expanduser()

        if not model_path.is_absolute():
            model_path = (ROOT / model_path).resolve()
    else:
        model_path = find_latest_model()

    if not model_path.exists():
        raise SystemExit(
            f"Trained model not found: {model_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 55)
    print("SECURISIGHT - ViT IMAGE DETECTION")
    print("=" * 55)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Model: {model_path}")
    print(f"Image: {image_path}")

    processor = AutoImageProcessor.from_pretrained(
        str(model_path)
    )

    model = AutoModelForImageClassification.from_pretrained(
        str(model_path)
    ).to(device)

    model.eval()

    label, confidence, probabilities = predict(
        image_path,
        model,
        processor,
        device,
    )

    print("\n" + "-" * 55)
    print("PREDICTION RESULTS")
    print("-" * 55)

    print(f"Prediction: {label}")
    print(f"Model confidence: {confidence * 100:.2f}%")

    print("\nClass probabilities:")

    for class_name, probability in probabilities.items():
        print(
            f"{class_name}: {probability * 100:.2f}%"
        )

    print("\nNote:")
    print(
        "Confidence represents the model's predicted probability, "
        "not a guarantee that the image is authentic or AI-generated."
    )

    print("=" * 55)


if __name__ == "__main__":
    main()
