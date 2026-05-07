import argparse
import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_utils import generate_answer, load_model

CHOICES = ["A", "B", "C", "D"]


def decode_base64_image(b64_str: str) -> Image.Image:
    image_data = base64.b64decode(b64_str)
    return Image.open(BytesIO(image_data)).convert("RGB")


def build_question(row) -> str:
    question = row["question"]
    options = ""
    for choice in CHOICES:
        if choice in row and pd.notna(row[choice]):
            options += f"\n{choice}. {row[choice]}"
    return f"{question}{options}\nAnswer with the option letter from the given choices directly."


def extract_choice(text: str) -> str:
    for char in text.upper():
        if char in CHOICES:
            return char
    return text.strip().upper()[0] if text.strip() else "A"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="bczhou/TinyLLaVA-3.1B")
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="results_mmbench.txt")
    parser.add_argument("--inject_custom_vision", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device

    model, tokenizer, image_processor = load_model(
        args.model_path, inject_custom_vision=args.inject_custom_vision
    )
    model = model.to(device).eval()

    df = pd.read_csv(args.data_file, sep="\t")

    correct = 0
    total = 0
    category_scores = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="MMBench"):
        try:
            image = decode_base64_image(row["image"])
        except Exception:
            continue

        question = build_question(row)
        pred = generate_answer(
            model, tokenizer, image_processor, image, question, device, max_new_tokens=5
        )
        pred_choice = extract_choice(pred)
        gt_choice = str(row["answer"]).strip().upper()

        is_correct = pred_choice == gt_choice
        if is_correct:
            correct += 1
        total += 1

        category = str(row.get("category", "unknown"))
        if category not in category_scores:
            category_scores[category] = {"correct": 0, "total": 0}
        category_scores[category]["correct"] += int(is_correct)
        category_scores[category]["total"] += 1

    overall_acc = correct / total if total > 0 else 0.0
    lines = [f"MMBench-dev overall accuracy: {overall_acc:.4f}  ({correct}/{total})\n"]

    for cat, counts in sorted(category_scores.items()):
        cat_acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0.0
        lines.append(f"  {cat}: {cat_acc:.4f}  ({counts['correct']}/{counts['total']})")

    output = "\n".join(lines)
    print(output)
    with open(args.output_file, "w") as f:
        f.write(output)


if __name__ == "__main__":
    main()
