import argparse
import os
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_utils import generate_answer, load_model

PERCEPTION_TASKS = {
    "existence", "count", "position", "color", "posters",
    "celebrity", "scene", "landmark", "artwork", "OCR",
}
COGNITION_TASKS = {
    "commonsense_reasoning", "numerical_calculation",
    "text_translation", "code_reasoning",
}


def normalize_answer(text: str) -> str:
    word = text.strip().split()[0].rstrip(".,!?").lower() if text.strip() else ""
    if word in ("yes",):
        return "Yes"
    if word in ("no",):
        return "No"
    return text.strip()


def load_subtask(subtask_dir: Path):
    txt_files = list(subtask_dir.glob("*.txt"))
    if not txt_files:
        return []
    questions = []
    with open(txt_files[0]) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                questions.append({"image": parts[0], "question": parts[1], "answer": parts[2]})
    return questions


def score_subtask(results):
    correct = sum(1 for r in results if r["pred"].lower() == r["gt"].lower())
    return correct / len(results) * 100 if results else 0.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="bczhou/TinyLLaVA-3.1B")
    parser.add_argument("--mme_root", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="results_mme.txt")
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

    mme_root = Path(args.mme_root)
    subtask_dirs = [d for d in mme_root.iterdir() if d.is_dir()]

    scores = {}

    for subtask_dir in sorted(subtask_dirs):
        subtask_name = subtask_dir.name
        questions = load_subtask(subtask_dir)
        if not questions:
            continue

        results = []
        for item in tqdm(questions, desc=subtask_name):
            image_path = subtask_dir / item["image"]
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            pred = generate_answer(
                model, tokenizer, image_processor, image, item["question"], device, max_new_tokens=10
            )
            results.append({"pred": normalize_answer(pred), "gt": item["answer"]})

        scores[subtask_name] = score_subtask(results)

    perception_score = sum(v for k, v in scores.items() if k in PERCEPTION_TASKS)
    cognition_score = sum(v for k, v in scores.items() if k in COGNITION_TASKS)
    total_score = perception_score + cognition_score

    lines = []
    for task, score in sorted(scores.items()):
        lines.append(f"{task}: {score:.2f}")
    lines.append(f"\nPerception: {perception_score:.2f}")
    lines.append(f"Cognition:  {cognition_score:.2f}")
    lines.append(f"Total:      {total_score:.2f}")

    output = "\n".join(lines)
    print(output)
    with open(args.output_file, "w") as f:
        f.write(output)


if __name__ == "__main__":
    main()
