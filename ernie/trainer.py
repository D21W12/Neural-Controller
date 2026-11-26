import torch
import torch.nn as nn

class REINFORCETrainer:

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, discount: float):
        self.model = model
        self.optimizer = optimizer
        self.discount = discount

    def step(self, states, actions, rewards):
        returns = self.returns(rewards)

        pi_a_s = self.model(states)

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




