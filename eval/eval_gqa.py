import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_utils import generate_answer, load_model


def normalize_answer(text: str) -> str:
    return text.strip().lower().rstrip(".,!?")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="bczhou/TinyLLaVA-3.1B")
    parser.add_argument("--questions_file", type=str, required=True)
    parser.add_argument("--image_folder", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="results_gqa.txt")
    parser.add_argument("--inject_custom_vision", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device

    model, tokenizer, image_processor = load_model(
        args.model_path, inject_custom_vision=args.inject_custom_vision
    )
    model = model.to(device).eval()

    with open(args.questions_file) as f:
        questions = json.load(f)

    image_folder = Path(args.image_folder)
    items = list(questions.items())
    if args.max_samples is not None:
        items = items[: args.max_samples]

    correct = 0
    total = 0

    for qid, item in tqdm(items, desc="GQA"):
        image_id = item["imageId"]
        image_path = image_folder / f"{image_id}.jpg"
        if not image_path.exists():
            continue

        image = Image.open(image_path).convert("RGB")
        pred = generate_answer(
            model, tokenizer, image_processor, image, item["question"], device, max_new_tokens=10
        )

        if normalize_answer(pred) == normalize_answer(item["answer"]):
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    result = f"GQA accuracy: {accuracy:.4f}  ({correct}/{total})"
    print(result)
    with open(args.output_file, "w") as f:
        f.write(result)


if __name__ == "__main__":
    main()
