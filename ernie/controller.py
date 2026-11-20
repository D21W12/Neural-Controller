import torch.nn as nn

from transformers import AutoTokenizer, BertModel


class NeuralController(nn.Module):
    ACTIONS = {0: "Continue", 1: "Intervene", 2: "Stop"}

    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.mlp = nn.Linear(self.bert.config.hidden_size, len(self.ACTIONS.keys()))
        self.device = "cpu"

    def forward(self, x: list[str]):
        tokenizer_output = self.tokenizer(x, padding=True, return_tensors="pt").to(self.device)
        output = self.bert(**tokenizer_output)
        return self.mlp(output.last_hidden_state[:, 0, :])

    def to(self, device):
        self.device = device
        self.bert.to(device)
        self.mlp.to(device)
        return self


if __name__ == "__main__":
    print("Initializing controller")
    controller = NeuralController().to("cpu")
    outputs = controller(["Hey ik ben Daan", "Hey, ik ben niet Daan"])
    print(outputs)
