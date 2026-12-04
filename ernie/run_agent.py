import argparse

import vllm

from .controller import NeuralController
from .agent import DeepResearchAgent
from .retriever import DenseRetriever


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("--index_path", type=str)
    parser.add_argument("--corpus_path", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--device", type=str)
    parser.add_argument("--controller", type=str, default="ernie")
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('--action_budget', type=int, default=4)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--tensor_parallel_size', type=int, default=1)
    parser.add_argument('--download_dir', type=str, default=None)

    args = parser.parse_args()

    retriever = DenseRetriever(
        device="cpu",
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

    controller = NeuralController()
    controller.to(args.device)

    agent = DeepResearchAgent(
        controller=controller,
        model=model,
        k=args.k,
        B=args.action_budget,
        retriever=retriever,
    )

    print("Researching deeply...")

    out, _, _ = agent.generate(
        question=args.query,
    )

    print(out)


if __name__ == "__main__":
    run()
