import string
import re

import torch

from collections import Counter

from torch.utils.data import DataLoader
from tqdm import trange

from .agent import DeepResearchAgent
from .controller import NeuralController
from .history import EpisodeHistory, ControllerHistory


class Trainer:

    def __init__(
            self,
            agent: DeepResearchAgent,
            controller: NeuralController,
            optimizer: torch.optim.Optimizer,
            discount: float,
    ):
        self.agent = agent
        self.controller = controller
        self.optimizer = optimizer
        self.discount = discount
        self.episode_history = EpisodeHistory()
        self.controller_history = ControllerHistory()

    def train(self, dataloader: DataLoader, epochs: int):
        self.controller.train()
        for e in trange(epochs):
            self._epoch(dataloader, e)

    def _epoch(self, dataloader: DataLoader, epoch: int):
        for batch in dataloader:

            # Initiate an empty batch of data
            actions_prob = []
            actions = []
            returns = []

            for query, answer in zip(*batch):

                # Generate the episode
                y, episode_actions_prob, episode_actions  = self.agent.generate(query)

                # Extracting the answer
                predicted = self.extract_answer(y)

                # Calculate the rewards
                rewards = torch.zeros(episode_actions_prob.shape[0])
                if rewards.numel() == 0:
                    continue

                rewards[-1] = self.final_reward(predicted, answer)

                # Store the data needed for training
                episode_returns = self.returns(rewards)
                actions_prob.append(episode_actions_prob)
                actions.append(episode_actions)
                returns.append(episode_returns)

                # Record training episode in history
                self.episode_history.record(
                    epoch=epoch,
                    question=query,
                    answer=answer,
                    generated=y,
                    reward=rewards[-1],
                    timesteps=len(episode_actions)
                )
                self.controller_history.record(
                    epoch=epoch,
                    question=query,
                    actions=episode_actions
                )

            if len(returns) == 0:
                continue

            # Concatenate all the data into one big batch
            device = self.controller.device
            actions_prob = torch.cat(actions_prob, dim=0)
            actions = torch.cat(actions).to(device)
            returns = torch.cat(returns, dim=0)

            # Make one training step
            self._step(actions_prob, actions, returns)

    def _step(self, actions_prob, actions, returns):

        print("Performing an update step...")
        print("CUDA before step:")
        print(torch.cuda.memory_summary())

        log = torch.log(actions_prob.gather(1, actions.unsqueeze(1)).squeeze()) * returns
        loss = -torch.mean(log)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        print("CUDA after step:")
        print(torch.cuda.memory_summary())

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