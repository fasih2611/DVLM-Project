from typing import Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

from vision_encoder import BaseVisionTower, MixtureOfVisualExperts, build_vision_tower

PALIGEMMA_MODEL_ID = "google/paligemma-3b-pt-224"
PALIGEMMA_VISION_HIDDEN_SIZE = 1152


# Your expert (BaseVisionTower subclass in vision_encoder.py) must return a
# float tensor of shape [B, 256, hidden_size] from its forward() method.
# 256 = 16×16 patches produced by paligemma-3b-pt-224; this must match exactly
# or PaliGemma's masked_scatter will raise.  hidden_size can be anything —
# inject_vision_tower() will rebuild multi_modal_projector if it differs from
# PALIGEMMA_VISION_HIDDEN_SIZE (1152).  For MoVE, set bypass_projector=True so
# your tower is expected to output directly in Gemma's 2048-d space instead.
#
# To plug in a new expert:
#   1. Subclass BaseVisionTower in vision_encoder.py, implement forward() and
#      the hidden_size / num_patches properties.
#   2. Return your tower from build_vision_tower() in vision_encoder.py.
#   3. Pass --inject_custom_vision at the CLI; inject_vision_tower() below
#      wraps it and wires it into model.vision_tower automatically.

class _SigLIPOutputWrapper:
    __slots__ = ("last_hidden_state",)

    def __init__(self, features: torch.Tensor):
        self.last_hidden_state = features


class _VisionTowerWrapper(nn.Module):
    def __init__(self, tower: BaseVisionTower):
        super().__init__()
        self.tower = tower

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> _SigLIPOutputWrapper:
        return _SigLIPOutputWrapper(self.tower(pixel_values))

    def set_text_embeds(self, embeds: torch.Tensor) -> None:
        if hasattr(self.tower, "set_text_embeds"):
            self.tower.set_text_embeds(embeds)

    @property
    def hidden_size(self) -> int:
        return self.tower.hidden_size


def build_projector(in_features: int, out_features: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.GELU(),
        nn.Linear(out_features, out_features),
    )


def register_text_embed_hook(model) -> None:
    def hook(module, input, output):
        vt = model.vision_tower
        if hasattr(vt, "set_text_embeds"):
            vt.set_text_embeds(output.detach())

    model.language_model.model.embed_tokens.register_forward_hook(hook)


def inject_vision_tower(
    model,
    vision_tower: Optional[BaseVisionTower] = None,
    bypass_projector: bool = False,
    update_projector: bool = True,
) -> None:
    if vision_tower is None:
        vision_tower = build_vision_tower()

    model.vision_tower = _VisionTowerWrapper(vision_tower)

    if bypass_projector:
        model.multi_modal_projector = nn.Identity()
    elif update_projector and vision_tower.hidden_size != PALIGEMMA_VISION_HIDDEN_SIZE:
        llm_hidden_size = model.config.text_config.hidden_size
        model.multi_modal_projector = build_projector(
            vision_tower.hidden_size, llm_hidden_size
        ).to(
            dtype=next(model.parameters()).dtype,
            device=next(model.parameters()).device,
        )


def load_model(
    model_path: str = PALIGEMMA_MODEL_ID,
    dtype: torch.dtype = torch.float16,
    inject_custom_vision: bool = False,
) -> Tuple:
    processor = PaliGemmaProcessor.from_pretrained(model_path)

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    if inject_custom_vision:
        tower = build_vision_tower()
        is_move = isinstance(tower, MixtureOfVisualExperts)
        inject_vision_tower(model, tower, bypass_projector=is_move)
        if is_move:
            register_text_embed_hook(model)

    return model, processor


def prepare_inputs(
    prompt: str,
    image: Image.Image,
    processor: PaliGemmaProcessor,
    device: str,
) -> dict:
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items()}


@torch.no_grad()
def generate_answer(
    model,
    processor: PaliGemmaProcessor,
    image: Image.Image,
    question: str,
    device: str,
    max_new_tokens: int = 128,
) -> str:
    prompt = f"answer en {question}"
    inputs = prepare_inputs(prompt, image, processor, device)
    input_len = inputs["input_ids"].shape[1]
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = output_ids[0][input_len:]
    return processor.decode(generated, skip_special_tokens=True).strip()
