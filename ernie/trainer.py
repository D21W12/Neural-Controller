import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from ernie.agent import DeepResearchAgent


class Trainer:

    def __init__(
            self,
            agent: DeepResearchAgent,
            controller: nn.Module,
            optimizer: torch.optim.Optimizer,
            discount: float
    ):
        self.agent = agent
        self.controller = controller
        self.optimizer = optimizer
        self.discount = discount

    def train(self, data: DataLoader, epochs: int):
        # TODO: Implement
        pass

    def _epoch(self, data: DataLoader):
        # TODO: Implement
        pass

    def _step(self, states, actions, rewards):
        returns = self.returns(rewards)

        pi_a_s = self.controller(states)

        log = torch.log(pi_a_s.gather(1, actions.unsqueeze(1)).squeeze()) * returns
        loss = -torch.mean(log)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def returns(self, rewards):
        returns = torch.zeros_like(rewards)
        running_returns = 0
        for i in range(rewards.numel() - 1, -1, -1):
            running_returns *= self.discount
            running_returns += rewards[i]
            returns[i] = running_returns
        return returns

    def rewards(self, y, y_hat, threshold: float = 0.5):
        return torch.tensor(
            [self.F1(y[i], y_hat[i]) >= threshold for i in range(len(y))],
            dtype=torch.float
        )

    @classmethod
    def F1(cls, y, y_hat):
        y = set(y.split())
        y_hat = set(y_hat.split())
        intersection = y & y_hat
        recall = len(intersection) / len(y)
        precision = len(intersection) / len(y_hat)
        return (2 * precision * recall) / (precision + recall)


