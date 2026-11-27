import argparse
import os.path

import torch

from torch.optim import Adam
from torch.utils.data import DataLoader

from ernie.agent import DeepResearchAgent
from ernie.controller import NeuralController
from ernie.dataset import HotpotQADataset
from ernie.trainer import Trainer


def train():

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str)
    parser.add_argument("--controller", type=str)
    parser.add_argument("--optimizer", type=str)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--discount", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument('-n', type=int, default=None)

    args = parser.parse_args()

    agent = DeepResearchAgent()
    controller = NeuralController()
    controller.to(args.device)

    # Load existing checkpoint if  available
    if os.path.isfile(args.controller):
        controller.load(args.controller)

    optimizer = Adam(controller.parameters(), lr=args.lr)

    # Load existing checkpoint if  available
    if os.path.isfile(args.optimizer):
        optimizer.load_state_dict(torch.load(args.optimizer))

    trainer = Trainer(
        agent=agent,
        controller=controller,
        optimizer=optimizer,
        discount=args.discount
    )

    dataset = HotpotQADataset(n=args.n, split="train")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    try:
        trainer.train(dataloader, epochs=args.epochs)
    finally:  # Make sure to save the most recent checkpoint after training, or if training crashes.
        torch.save(controller.state_dict(), args.controller)
        torch.save(optimizer.state_dict(), args.optimizer)


if __name__ == "__main__":
    train()