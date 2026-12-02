from functools import reduce

import torch

from torch.utils.data import DataLoader
from tqdm import trange

# from ernie.agent import DeepResearchAgent
from ernie.controller import NeuralController
from ernie.history import History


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
        self.history = History()

    def train(self, dataloader: DataLoader, epochs: int):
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

                # Calculate the rewards
                rewards = torch.zeros(episode_actions_prob.shape[0])
                rewards[-1] = self.final_reward(y, answer)

                # Store the data needed for training
                episode_returns = self.returns(rewards)
                actions_prob.append(episode_actions_prob)
                actions.append(episode_actions)
                returns.append(episode_returns)

                # Record training episode in history
                self.history.record(
                    epoch=epoch,
                    question=query,
                    answer=answer,
                    generated=y,
                    reward=rewards[-1],
                    timesteps=len(episode_actions)
                )

            # Concatenate all the data into one big batch
            actions_prob = torch.cat(actions_prob, dim=0)
            actions = torch.cat(actions)
            returns = torch.cat(returns, dim=0)

            # Make one training step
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

    @classmethod
    def extract_answer(cls, y):
        start, end = y.rfind("<answer>"), y.rfind("</answer>")
        if start == -1 or end == -1:
            y_hat = ""
        else:
            y_hat = y[start + len("<answer>"):end]
        return y_hat

    def final_reward(self, y, answer):
        # Extract the answer
        y_hat = self.extract_answer(y)

        if y_hat == "":
            return 0
        return 1 if self.F1(answer, y_hat) > self.threshold else -1

    @classmethod
    def F1(cls, y: str, y_hat: str):

        # If we have an empty string the F1 score is 0
        if not y or not y_hat: return 0

        # Get the list of words
        y.lower(), y_hat.lower()
        y = y.split()
        y_hat = y_hat.split()

        recall = cls.recall(y, y_hat)
        precision = cls.precision(y, y_hat)

        if precision == 0 or recall == 0: return 0
        return (2 * precision * recall) / (precision + recall)

    @classmethod
    def recall(cls, y: list[str], y_hat: list[str]):
        intersection = reduce(lambda x, y: x + y, map(lambda x: y_hat.count(x), y))
        return intersection / len(y)

    @classmethod
    def precision(cls, y: list[str], y_hat: list[str]):
        intersection = reduce(lambda x, y: x + y, map(lambda x: y_hat.count(x), y))
        return intersection / len(y_hat)


if __name__ == "__main__":
    y = "Ik denk dat ik het antwoord heb. <answer>Daan</answer>"
    answer = "Daan"
    trainer = Trainer(
        None,
        None,
        None,
        0.95,
        0.5
    )
    print(trainer.final_reward(y, answer))
