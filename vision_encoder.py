from abc import ABC, abstractmethod
from typing import List, Optional

import torch
import torch.nn as nn


class BaseVisionTower(nn.Module, ABC):

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pass

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        pass

    @property
    @abstractmethod
    def num_patches(self) -> int:
        pass

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device


class TextConditionedRouter(nn.Module):
    def __init__(self, text_embed_dim: int, num_experts: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_experts),
        )

    def forward(self, text_embeds: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(text_embeds.mean(dim=1)), dim=-1)


class MixtureOfVisualExperts(nn.Module, ABC):
    def __init__(self, towers: List[BaseVisionTower], llm_hidden_size: int):
        super().__init__()
        self.towers = nn.ModuleList(towers)
        self.router = TextConditionedRouter(
            text_embed_dim=llm_hidden_size, num_experts=len(towers)
        )
        self._text_embeds: Optional[torch.Tensor] = None

    def set_text_embeds(self, text_embeds: torch.Tensor) -> None:
        self._text_embeds = text_embeds

    @abstractmethod
    def combine(self, features: List[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
        pass

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = [tower(images) for tower in self.towers]
        weights = self.router(self._text_embeds)
        return self.combine(features, weights)


def build_vision_tower() -> nn.Module:
    raise NotImplementedError
