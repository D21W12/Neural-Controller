import argparse

from .controller import NeuralController
from ernie.legacy.retriever import RetrieverConfig
from .agent import DeepResearchAgent


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("--index_path", type=str)
    parser.add_argument("--corpus_path", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--device", type=str)
    parser.add_argument("--controller", type=str, default="ernie")
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('-k', type=int, default=5)
    parser.add_argument('--action_budget', type=int, default=4)
    parser.add_argument('--tensor_parallel_size', type=int, default=1)

    args = parser.parse_args()

    retriever_config = RetrieverConfig(args.index, args.corpus_path)

    controller = NeuralController()
    controller.to(args.device)

    agent = DeepResearchAgent(
        controller=controller,
        model=args.model,
        k=args.k,
        B=args.action_budget,
        retriever_config=retriever_config,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    print("Researching deeply...")

    out, _, _ = agent.generate(
        question=args.query,
        B=args.max_steps,
    )

    print(out)
