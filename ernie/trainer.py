import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import trange

from ernie.agent import DeepResearchAgent
from ernie.controller import NeuralController


class Trainer:

    def __init__(
            self,
            agent: DeepResearchAgent,
            controller: NeuralController,
            optimizer: torch.optim.Optimizer,
            discount: float,
            threshold: float,
    ):
        self.agent = agent
        self.controller = controller
        self.optimizer = optimizer
        self.discount = discount
        self.threshold = threshold

    def train(self, dataloader: DataLoader, epochs: int):
        for e in trange(epochs):
            self._epoch(dataloader)

    def _epoch(self, dataloader: DataLoader):
        for batch in dataloader:
            actions_prob = []
            actions = []
            returns = []
            for query, answer in zip(*batch):
                y, episode_actions_prob, episode_actions  = self.agent.generate(query)
                rewards = torch.zeros(episode_actions_prob.shape[0])
                rewards[-1] = self.final_reward(y, answer)
                episode_returns = self.returns(rewards)
                actions_prob.append(episode_actions_prob)
                actions.append(episode_actions)
                returns.append(episode_returns)
            actions_prob = torch.cat(actions_prob, dim=0)
            actions = torch.cat(actions)
            returns = torch.cat(returns, dim=0)
            self._step(actions_prob, actions, returns)

    def _step(self, actions_prob, actions, returns):

        log = torch.log(actions_prob.gather(1, actions.unsqueeze(1)).squeeze()) * returns
        loss = -torch.mean(log)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def returns(self, rewards):
        returns = torch.zeros_like(rewards, device=self.controller.device)
        running_returns = 0
        for i in range(rewards.numel() - 1, -1, -1):
            running_returns *= self.discount
            running_returns += rewards[i]
            returns[i] = running_returns
        return returns

    def final_reward(self, y, answer):
        # Extract the answer
        start, end = y.rfind("<answer>"), y.rfind("</answer>")
        if start == -1 or end == -1:
            predicted = ""
        else:
            predicted = y[start + len("<answer>"):end]

        return 1 if self.F1(answer, predicted) > self.threshold else -1

    @classmethod
    def F1(cls, y, y_hat):
        if not y or not y_hat: return 0
        y.lower(), y_hat.lower()
        y = set(y.split())
        y_hat = set(y_hat.split())
        intersection = y & y_hat

        # If there is no intersection return 0
        if not intersection: return 0

        recall = len(intersection) / len(y)
        precision = len(intersection) / len(y_hat)
        return (2 * precision * recall) / (precision + recall)
