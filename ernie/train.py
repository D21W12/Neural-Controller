import argparse
import os

import torch
import vllm

from torch.optim import Adam
from torch.utils.data import DataLoader

from .retriever import DenseRetriever
from .agent import DeepResearchAgent
from .controller import NeuralController
from .dataset import HotpotQADataset
from .trainer import Trainer


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_controller", type=str)
    parser.add_argument("--checkpoint_optimizer", type=str)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--subset_size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--discount", type=float, default="0.99")
    parser.add_argument("--batch_size", type= int, default=1)
    parser.add_argument("--index_path", type=str)
    parser.add_argument("--corpus_path", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--device_controller", type=str, default="cuda")
    parser.add_argument("--device_retriever", type=str, default="cpu")
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('--action_budget', type=int, default=4)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--tensor_parallel_size', type=int, default=1)
    parser.add_argument('--download_dir', type=str, default=None)

    args = parser.parse_args()

    controller = NeuralController()
    controller.to(args.device_controller)

    retriever = DenseRetriever(
        device=args.device_retriever,
        corpus_path=args.corpus_path,
        index_dir=args.index_path,
        topk=args.k,
        retrieval_use_fp16=True,
        retriever_name="bge",
        retrieval_batch_size=1,
        retrieval_query_max_length=512,
    )

    model = vllm.LLM(
        model=args.model,
        download_dir=args.download_dir,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.9,
        quantization="awq",
        dtype="float16"
    )

    agent = DeepResearchAgent(
        controller=controller,
        model=model,
        k=args.k,
        B=args.action_budget,
        retriever=retriever,
        train=True,
    )

    # Load existing checkpoint if  available
    if os.path.isfile(args.checkpoint_controller):
        controller.load(args.checkpoint_controller)

    params = [
        {"params": controller.bert.parameters(), "lr": 5e-5},
        {"params": controller.head.parameters(), "lr": args.lr}
    ]
    optimizer = Adam(controller.parameters(), lr=args.lr)

    # Load existing checkpoint if  available
    if os.path.isfile(args.checkpoint_optimizer):
        checkpoint = torch.load(args.checkpoint_optimizer)
        optimizer.load_state_dict(checkpoint)

    trainer = Trainer(
        agent=agent,
        controller=controller,
        optimizer=optimizer,
        discount=args.discount,
    )

    dataset = HotpotQADataset(n=args.subset_size, split="train")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    trainer.train(dataloader, epochs=args.epochs)

    torch.save(controller.state_dict(), args.checkpoint_controller)
    torch.save(optimizer.state_dict(), args.checkpoint_optimizer)

    trainer.episode_history.save(args.checkpoint_controller + "-episode-history.csv")
    trainer.controller_history.save(args.checkpoint_controller + "-controller-history.csv")


if __name__ == "__main__":
    train()
