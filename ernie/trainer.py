import string
import re

import torch

from collections import Counter

from torch.utils.data import DataLoader
from tqdm import trange

from .agent import DeepResearchAgent
from .controller import NeuralController
from .history import EpisodeHistory, ControllerHistory


class Baseline:

    def __init__(self, weight: float = 0.95):
        self.value = None
        self.weight = weight

    def update(self, x: float):
        if self.value is None:
            self.value = x
        else:
            self.value = self.weight * self.value + (1 - self.weight) * x


class Trainer:

    def __init__(
            self,
            agent: DeepResearchAgent,
            controller: NeuralController,
            optimizer: torch.optim.Optimizer,
            discount: float,
            continue_from: int = 0,
    ):
        self.agent = agent
        self.controller = controller
        self.optimizer = optimizer
        self.discount = discount
        self.episode_history = EpisodeHistory()
        self.controller_history = ControllerHistory()
        self.baseline = Baseline(0.95)
        self.continue_from = continue_from

    def train(
            self,
            dataloader: DataLoader,
            epochs: int,
            checkpoint_controller: str,
            checkpoint_optimizer: str,
    ):
        self.controller.train()
        for e in trange(epochs):
            print(f"Start epoch {e}")
            self._epoch(dataloader, e)
            print(f"Finished epoch {e}")

            torch.save(self.controller.state_dict(), checkpoint_controller)
            torch.save(self.optimizer.state_dict(), checkpoint_optimizer)

            self.episode_history.save(checkpoint_controller + f"-episode-history-{self.continue_from}.csv")
            self.controller_history.save(checkpoint_controller + f"-controller-history-{self.continue_from}.csv")

    def _epoch(self, dataloader: DataLoader, epoch: int):
        for batch in dataloader:

            for query, answer in zip(*batch):

                # Generate the episode
                y, log_probs, actions  = self.agent.generate(query)

                # Extracting the answer
                predicted = self.extract_answer(y)

                # Calculate the rewards
                rewards = torch.zeros(log_probs.shape[0])
                if rewards.numel() == 0:
                    continue

                rewards[-1] = self.final_reward(predicted, answer)

                # Store the data needed for training
                returns = self.returns(rewards)

                # Record training episode in history
                self.episode_history.record(
                    epoch=epoch + self.continue_from,
                    question=query,
                    answer=answer,
                    generated=y,
                    reward=rewards[-1].item(),
                    timesteps=len(actions)
                )
                self.controller_history.record(
                    epoch=epoch + self.continue_from,
                    question=query,
                    actions=actions
                )

                # Make one training step
                self._step(log_probs, returns)

    def _step(self, log_probs, returns):
        baseline = self.baseline.value if self.baseline.value is not None else returns.mean().item()

        loss = -(log_probs * (returns - baseline)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.controller.parameters(), 1.0)
        self.optimizer.step()

        # Update the baseline with the average returns
        self.baseline.update(returns.mean().item())

    def returns(self, rewards):
        returns = torch.zeros_like(rewards, device=self.controller.device)
        running_returns = 0
        for i in range(rewards.numel() - 1, -1, -1):
            running_returns *= self.discount
            running_returns += rewards[i]
            returns[i] = running_returns
        return returns

    @classmethod
    def extract_answer(cls, y):
        start, end = y.rfind("<answer>"), y.rfind("</answer>")
        if start == -1 or end == -1:
            y_hat = ""
        else:
            y_hat = y[start + len("<answer>"):end]
        return y_hat

    def final_reward(self, predicted, answer):

        # Missing, empty or whitespace-only answer
        if not predicted.strip():
            return -1

        return self.F1(answer, predicted)

    @classmethod
    def normalize(cls, text: str) -> str:
        """Lowercase, strip punctuation and articles, collapse whitespace."""
        text = text.lower()
        text = "".join(ch for ch in text if ch not in string.punctuation)
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        return " ".join(text.split())

    @classmethod
    def F1(cls, prediction: str, answer: str):
        pred_tokens = cls.normalize(prediction).split()
        ref_tokens = cls.normalize(answer).split()

        # If either side is empty, F1 is 1 only when both are empty
        if not pred_tokens or not ref_tokens:
            return float(pred_tokens == ref_tokens)

        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0

        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":
    predicted = "16 years old"
    answer = "16 years"
    print(Trainer.F1(predicted, answer))