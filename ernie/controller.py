from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn

from transformers import AutoTokenizer, BertModel


class Controller(ABC, nn.Module):
    ACTIONS = {0: "Continue", 1: "Intervene", 2: "Stop"}

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__()

    @abstractmethod
    def forward(self, x: list[str]):
        pass

    @abstractmethod
    def load(self, path: str):
        pass


class NeuralController(Controller):

    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.tokenizer.truncation_side = "left"  # Make sure the left is truncated

        self.bert = BertModel.from_pretrained("bert-base-uncased")

        self.head = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, len(self.ACTIONS)),
            nn.Softmax()
        )
        self.device = "cpu"

    def forward(self, x: list[str]):
        tokenizer_output = self.tokenizer(
            x,
            padding=True,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)
        output = self.bert(**tokenizer_output)
        return self.head(output.last_hidden_state[:, 0, :])

    def to(self, device):
        self.device = device
        self.bert.to(device)
        self.head.to(device)
        return self

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device))

    def train(self, mode: bool = True):
        super().train(mode)
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        for layer in self.bert.encoder.layer[:9]:
            for param in layer.parameters():
                param.requires_grad = False
        return self


class DummyController(Controller):
    def forward(self, x: list[str]):
        return [0 for _ in x]

    def load(self, path: str):
        pass


if __name__ == "__main__":
    print("Initializing controller")
    controller = NeuralController().to("cpu")
    outputs = controller(["Hey ik ben Daan", "Hey, ik ben niet Daan"])
    print(outputs)
