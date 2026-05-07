import argparse

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    PaliGemmaForConditionalGeneration,
    PaliGemmaProcessor,
    Trainer,
    TrainingArguments,
)

from data.dataset import LLaVADataCollator, LLaVAVQADataset
from model_utils import inject_vision_tower, register_text_embed_hook
from vision_encoder import MixtureOfVisualExperts, build_vision_tower


def freeze_vision_tower(model):
    vt = model.vision_tower
    inner = vt.tower if hasattr(vt, "tower") else vt
    if isinstance(inner, MixtureOfVisualExperts):
        for tower in inner.towers:
            for param in tower.parameters():
                param.requires_grad = False
    else:
        for param in inner.parameters():
            param.requires_grad = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="google/paligemma-3b-pt-224")
    parser.add_argument("--annotation_file", type=str, required=True)
    parser.add_argument("--image_folder", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./checkpoints/baseline")
    parser.add_argument("--inject_custom_vision", action="store_true")
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--per_device_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()

    processor = PaliGemmaProcessor.from_pretrained(args.model_name_or_path)

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    if args.inject_custom_vision:
        tower = build_vision_tower()
        is_move = isinstance(tower, MixtureOfVisualExperts)
        inject_vision_tower(model, tower, bypass_projector=is_move)
        if is_move:
            register_text_embed_hook(model)

    model.enable_input_require_grads()
    freeze_vision_tower(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = LLaVAVQADataset(
        annotation_file=args.annotation_file,
        image_folder=args.image_folder,
        processor=processor,
        max_length=args.max_seq_length,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        gradient_checkpointing=True,
        report_to="none",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=LLaVADataCollator(processor),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
