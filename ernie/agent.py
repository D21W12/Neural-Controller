import vllm
import torch

from .controller import NeuralController


class DeepResearchAgent:
    TEMPLATE = ("Answer the given question. You must conduct reasoning inside "
                "<think> and </think> first every time you get new information. "
                "After reasoning, if you find you lack some knowledge, you can call "
                "a search engine by <search> query </search>, and it will return the "
                "top searched results between <information> and </information>. You "
                "can search as many times as you want. If you find no further external "
                "knowledge needed, you can directly provide the answer inside <answer> "
                "and </answer> without detailed illustrations. For example, <answer> "
                "xxx </answer>. Question: ")

    def __init__(self, model: str, device: str, **kwargs):
        self.controller = NeuralController().to(device)
        self.llm = vllm.LLM(model=model, **kwargs)
        self.retriever = ...

    # TODO: Add the controller and critical rethinker into the loop, save the action of the controller at each step.
    def generate(self, question, B):
        y = f"{self.TEMPLATE} {question}."
        b = 0
        while b < B:
            y_b = ""
            while True:
                y_t = self.llm.generate(y + y_b)
                y_b += y_t
                if y_t in ["</search>", "</answer>", "<eos>"]: break
            y += y_b
            if "<search>" in y_b and "</search>" in y_b:
                # Extract query
                start, end =y_b.rfind("<search>"), y_b.rfind()
                q = y_b[start + len("<search>"):end + len("</search>")]

                # Retrieve relevant documents
                d = ...  # TODO: Retrieve results and process them.
                y += f"<information>{d}</information>"
            elif "<answer>" in y_b and "</answer>" in y_b:
                return y
            else:
                y += "My action is not correct. Let me rethink."
            b += 1

            # Controller stuff

            # Obtain control signal with argmax (might do softmax probabilistic sampling if we feel like it)
            control_signal = torch.argmax(self.controller([y_b])[0])

            # Controller says "CONTINUE"
            if control_signal == 0:
                continue

            # Controller says "INTERVENE"
            # TODO: Determine specifics
            if control_signal == 1:
                pass

            # Controller says "STOP"
            # TODO: Determine specifics
            if control_signal == 2:
                # Prompt model to produce answers
                pass
