import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_utils import generate_answer, load_model

SPLITS = ["adversarial", "popular", "random"]


def normalize_answer(text: str) -> str:
    word = text.strip().split()[0].rstrip(".,!?").lower() if text.strip() else ""
    return "yes" if word == "yes" else "no"


def compute_metrics(results):
    tp = sum(1 for r in results if r["pred"] == "yes" and r["gt"] == "yes")
    fp = sum(1 for r in results if r["pred"] == "yes" and r["gt"] == "no")
    tn = sum(1 for r in results if r["pred"] == "no" and r["gt"] == "no")
    fn = sum(1 for r in results if r["pred"] == "no" and r["gt"] == "yes")

    accuracy = (tp + tn) / len(results) if results else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def load_jsonl(path: Path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="google/paligemma-3b-pt-224")
    parser.add_argument("--pope_root", type=str, required=True)
    parser.add_argument("--image_folder", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="results_pope.txt")
    parser.add_argument("--inject_custom_vision", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device

    model, processor = load_model(
        args.model_path, inject_custom_vision=args.inject_custom_vision
    )
    model = model.to(device).eval()

    pope_root = Path(args.pope_root)
    image_folder = Path(args.image_folder)
    all_lines = []

    for split in SPLITS:
        candidates = list(pope_root.glob(f"*{split}*.json")) + list(pope_root.glob(f"*{split}*.jsonl"))
        if not candidates:
            print(f"No file found for split: {split}")
            continue

        items = load_jsonl(candidates[0])
        results = []

        for item in tqdm(items, desc=split):
            image_path = image_folder / item["image"]
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            pred = generate_answer(
                model, processor, image, item["text"], device, max_new_tokens=10
            )
            results.append({"pred": normalize_answer(pred), "gt": item["label"].lower()})

        metrics = compute_metrics(results)
        line = (
            f"{split}: accuracy={metrics['accuracy']:.4f}  "
            f"precision={metrics['precision']:.4f}  "
            f"recall={metrics['recall']:.4f}  "
            f"f1={metrics['f1']:.4f}"
        )
        print(line)
        all_lines.append(line)

    with open(args.output_file, "w") as f:
        f.write("\n".join(all_lines))


if __name__ == "__main__":
    main()
