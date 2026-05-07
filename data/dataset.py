import json
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import PaliGemmaProcessor

IGNORE_INDEX = -100


class LLaVAVQADataset(Dataset):
    def __init__(
        self,
        annotation_file: str,
        image_folder: str,
        processor: PaliGemmaProcessor,
        max_length: int = 512,
    ):
        with open(annotation_file) as f:
            all_data = json.load(f)

        self.data = [
            item for item in all_data
            if len(item["conversations"]) == 2
            and item["conversations"][0]["from"] == "human"
            and "image" in item
        ]

        self.image_folder = Path(image_folder)
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]

        image = Image.open(self.image_folder / item["image"]).convert("RGB")

        question = item["conversations"][0]["value"].replace("<image>", "").strip()
        answer = item["conversations"][1]["value"].strip()

        prompt = f"answer en {question}"
        full_text = prompt + answer

        prompt_inputs = self.processor(
            text=prompt, images=image, return_tensors="pt",
            max_length=self.max_length, truncation=True,
        )
        full_inputs = self.processor(
            text=full_text, images=image, return_tensors="pt",
            max_length=self.max_length, truncation=True,
        )

        input_ids = full_inputs["input_ids"][0]
        prompt_len = prompt_inputs["input_ids"].shape[1]

        labels = input_ids.clone()
        labels[:prompt_len] = IGNORE_INDEX

        return {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": full_inputs["pixel_values"][0],
            "attention_mask": full_inputs["attention_mask"][0],
            "token_type_ids": full_inputs["token_type_ids"][0],
        }


class LLaVADataCollator:
    def __init__(self, processor: PaliGemmaProcessor):
        self.processor = processor

    def __call__(self, features: List[Dict]) -> Dict:
        pad_id = self.processor.tokenizer.pad_token_id
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]
        attention_masks = [f["attention_mask"] for f in features]
        token_type_ids = [f["token_type_ids"] for f in features]
        pixel_values = torch.stack([f["pixel_values"] for f in features])

        max_len = max(len(ids) for ids in input_ids)
        padded_ids, padded_labels, padded_masks, padded_ttids = [], [], [], []

        for ids, labs, mask, ttids in zip(input_ids, labels, attention_masks, token_type_ids):
            pad_len = max_len - len(ids)
            padded_ids.append(torch.cat([ids, torch.full((pad_len,), pad_id, dtype=torch.long)]))
            padded_labels.append(torch.cat([labs, torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)]))
            padded_masks.append(torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)]))
            padded_ttids.append(torch.cat([ttids, torch.zeros(pad_len, dtype=torch.long)]))

        return {
            "input_ids": torch.stack(padded_ids),
            "labels": torch.stack(padded_labels),
            "attention_mask": torch.stack(padded_masks),
            "token_type_ids": torch.stack(padded_ttids),
            "pixel_values": pixel_values,
        }
