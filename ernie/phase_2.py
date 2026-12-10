import argparse
import os

import vllm
import pandas as pd

from .retriever import DenseRetriever
from .agent import DeepResearchAgent
from .controller import NeuralController


def extract_answer(y):
    start, end = y.rfind("<answer>"), y.rfind("</answer>")
    if start == -1 or end == -1:
        y_hat = ""
    else:
        y_hat = y[start + len("<answer>"):end]
    return y_hat

def load_dataset(dataset_file):
    """Load dataset from JSONL file."""
    questions, answers = [], []
    if os.path.exists(dataset_file):
        with open(dataset_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                if data.get("question") and data.get("answer"):
                    questions.append(data["question"])
                    answers.append(data["answer"])
    return questions, answers


def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_controller", type=str)
    parser.add_argument("--index_path", type=str)
    parser.add_argument("--corpus_path", type=str)
    parser.add_argument("--queries_path", type=str)
    parser.add_argument("--output_path", type=str)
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
        train=False,
    )

    # Load existing checkpoint if  available
    if os.path.isfile(args.checkpoint_controller):
        controller.load(args.checkpoint_controller)

    questions, answers = load_dataset(args.queries_path)
    output = []

    for question, answer in zip(questions, answers):
        y, _, _  = agent.generate(question)
        generated = extract_answer(y)
        output.append({
            "answer": answer,
            "generated": generated
        })

    df = pd.DataFrame(output)
    df.to_csv(args.output_path)






if __name__ == "__main__":
    evaluate()
