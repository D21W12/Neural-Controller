import vllm
import torch

from .retriever import BaseRetriever


class DeepResearchAgentNoController:
    TEMPLATE = ("Answer the given question. You must conduct reasoning inside "
                "<think> and </think> first every time you get new information. "
                "After reasoning, if you find you lack some knowledge, you can call "
                "a search engine by <search> query </search>, you must then wait and it will return "
                "the top searched results between <information> and </information>. You "
                "can search as many times as you want. If you find no further external "
                "knowledge needed, you can directly provide the answer inside <answer> "
                "and </answer> without detailed illustrations. For example, <answer> "
                "xxx </answer>. Question: ")
    STOP = ("You have now reached the maximum context length you can handle. "
            "You should stop making tool calls and, based on all the information "
            "above, think again and provide what you consider the most likely answer. "
            "If the evidence is insufficient to answer, respond with 'no candidate'. "
            "\n"
            "Based on the evidence gathered so far, provide a concise answer. "
            "IMPORTANT: The <answer> tag must contain ONLY the short "
            "factual answer,no explanations, no reasoning, no bullet points. Put all "
            "reasoning inside <think>. "
            "Here is an example: "
            "<think> your reasoning over the collected evidence </think>\n"
            "<answer> your short answer </answer>"
            )

    def __init__(
            self,
            model: vllm.LLM,
            retriever: BaseRetriever,
            k: int,
            B: int = 4,
            train: bool = False,
            **kwargs,
    ):
        self.llm = model
        self.k = k
        self.B = B
        self.train = train
        self.retriever = retriever

    def generate(self, question) -> tuple[str, torch.Tensor, torch.Tensor]:
        """
        Generates an answer to a question using SearchR1 while monitoring if the agent stagnates.

        :param question: Question the agent needs to answer
        :param B: Maximum number of turns the agent can take
        :return: A tuple of (Context, tensor of controller outputs of shape (N, 3), list[intermediate turns])
        """
        y = f"{question}."
        b = 0
        log_probs = []
        actions = []
        while b < self.B:
            prompt, y = self._build_prompt(self.TEMPLATE, y, "<think>")
            y_b = self._llm_generate(prompt)
            y += y_b
            print(y)
            print(y_b.find("<answer>"), y_b.find("</answer>"))
            print("Iteration: ", b)
            # Verify if generation actually ends in
            if y_b.find("<search>") != -1 and y_b.find("</search>") != -1:
                y = self._retrieve(y, y_b)
            elif y_b.find("<answer>") != -1 and y_b.find("</answer>") != -1:
                return y
            else:
                print("Action incorrect")
                y += "My action is not correct. Let me rethink."
                b += 1
                continue
            b += 1

        # Out of turns
        y += self._stop(question, y)
        return y

    def _retrieve(self, y, y_b):
        print("Retrieving...")
        # Extract query
        start, end = y_b.rfind("<search>"), y_b.rfind("</search>")
        if start == -1 or end < start:
            return y

        q = y_b[start + len("<search>"):end]

        # Retrieve relevant documents
        docs = self.retriever.search(q)
        y += "<information>"
        for doc in docs:
            y += doc["contents"] + "\n"
        return y + "</information>"

    def _build_prompt(self, system_prompt, context, prefix="<think>"):
        tok = self.llm.get_tokenizer()
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": context}],
            tokenize=False,
            add_generation_prompt=True,
        )
        context += prefix
        return prompt + prefix, context

    def _llm_generate(
            self,
            prompt,
            temperature=0.5,
            stop=["</search>", "</answer>", "<information>"]):
        params = vllm.SamplingParams(
            max_tokens=512,
            stop=stop,
            include_stop_str_in_output=True,
            temperature=temperature,
        )
        print("Generating...")
        out = self.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        text = out.text

        if out.stop_reason == "<information>":
            # Strip the tag, then force a search query if none was written yet
            text = text[: -len("<information>")]
            if "<search>" not in text:
                prompt2 = prompt + text + "\n<search>"
                out2 = self.llm.generate([prompt2], params, use_tqdm=False)[0].outputs[0]
                text = text + "\n<search>" + out2.text
        return text

    def _stop(self, question, y):
        prompt, y = self._build_prompt(self.TEMPLATE, y + self.STOP, prefix="<think>")
        out = self._llm_generate(prompt, stop=["</answer>"], temperature=0)
        return "<think>" + out