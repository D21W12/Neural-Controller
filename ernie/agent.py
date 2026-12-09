import re

import vllm
import torch

from .controller import Controller
from .retriever import BaseRetriever


class DeepResearchAgent:
    TEMPLATE = ("Answer the given question. You must conduct reasoning inside "
                "<think> and </think> first every time you get new information. "
                "After reasoning, if you find you lack some knowledge, you can call "
                "a search engine by <search> query </search>, you must then wait and it will return "
                "the top searched results between <information> and </information>. You "
                "can search as many times as you want. If you find no further external "
                "knowledge needed, you can directly provide the answer inside <answer> "
                "and </answer> without detailed illustrations. For example, <answer> "
                "xxx </answer>. Question: ")

    CRITICAL_RETHINKER = ("You are a critical rethinking agent for an iterative deep research agent. "
                          "The research agent answers complex questions by repeatedly generating "
                          "sub-queries, retrieving documents, and reasoning over the results. A "
                          "controller monitors this process, and determines based on the current "
                          "search trajectory if the trajectory has stagnated -- retrieving the "
                          "same documents and repeating similar queries -- the controller triggers "
                          "you to redirect the search."
                          "\n"
                          "Your task is to:"
                          "1. Critically assess why the current search trajectory is stuck."
                          "2. Generate a creative, fundamentally different search query to break out of the loop."
                          "\n"
                          "== Inputs =="
                          "- Original question: The user's top-level research question. Your new query "
                          "must remain relevant to this question. "
                          "- Last N turns: The most recent search iterations, each containing:"
                          "  <think>xxx</think> blocks, the agent's reasoning about what to search next. "
                          "  <search></search> blocks, the sub-query the agent issued to the retriever. "
                          "\n"
                          "== Outputs =="
                          "1. Inside a <rethink> reasoning </rethink> block: "
                          "- Explain why the search trajectory is stuck. "
                          "- Identify which query patterns are being repeated and why they fail to "
                          "retrieve new relevant documents. "
                          "- Suggest a fundamentally different angle or perspective to explore. "
                          "\n"
                          "2. Inside a <search> query </search> block:"
                          "- A creative, fundamentally different search query to redirect the trajectory. "
                          "- Must target an unexplored aspect of the original question and use substantially "
                          "different terminology. "
                          "- Must be concise, keyword-based, and specific."
                          "\n"
                          "Example response: "
                          "<rethink> Your reasoning here </rethink> "
                          "<search> Your new search query here </search> "
                          "Please do not provide your reasoing in <think> </think> blocks."
                          )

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
            controller: Controller,
            model: vllm.LLM,
            retriever: BaseRetriever,
            k: int,
            B: int = 4,
            train: bool = False,
            **kwargs,
    ):
        self.controller = controller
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
                return self._results(y, log_probs, actions)
            else:
                print("Action incorrect")
                y += "My action is not correct. Let me rethink."
                b += 1
                continue
            b += 1

            # Controller stuff

            # Obtain control signal with argmax (might do softmax probabilistic sampling if we feel like it)
            logits = self.controller([y + f"The original question was: {question}"])[0]
            if self.train:
                dist = torch.distributions.Categorical(logits=logits)
                control_signal = dist.sample()
                log_prob = dist.log_prob(control_signal)
            else:
                control_signal = int(torch.argmax(logits))
                log_prob = torch.log_softmax(logits, dim=-1)[control_signal]

            log_probs.append(log_prob)
            actions.append(control_signal)

            if b == self.B:
                control_signal = 2

            print("Controller action: ", control_signal)
            # Controller says "CONTINUE"
            if control_signal == 0:
                print("Continuing")
                continue

            # Controller says "INTERVENE"
            if control_signal == 1:
                print("Intervening")
                rethink_output = self._reevaluate(question, y)
                y += rethink_output
                print("Rethink output: ", rethink_output)
                y = self._retrieve(y, rethink_output)
                b += 1

            # Controller says "STOP"
            if control_signal == 2:
                print("Stopping")
                # Prompt model to produce answers
                y += self._stop(question, y)
                return self._results(y, log_probs, actions)

        # Out of turns
        y += self._stop(question, y)
        return self._results(y, log_probs, actions)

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

    def _stop(self, question, y):
        prompt, y = self._build_prompt(self.TEMPLATE, y + self.STOP, prefix="<think>")
        out = self._llm_generate(prompt, stop=["</answer>"], temperature=0)
        return "<think>" + out

    def _reevaluate(self, question, y):
        context = f"Question: {question}\n\nResearch trajectory so far:\n{y}"
        prompt, _ = self._build_prompt(self.CRITICAL_RETHINKER, context, prefix="<rethink>")
        out = self._llm_generate(prompt, stop=["</search>"], temperature=0.8)
        return "<rethink>" + out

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

    def _results(self, y, log_probs, actions) -> tuple[str, torch.Tensor, torch.Tensor]:
        """Builds the return value, also when the controller was never called."""
        if log_probs:
            probs_tensor = torch.stack(log_probs)
        else:
            probs_tensor = torch.empty(0)

        actions_tensor = torch.tensor([int(a) for a in actions], dtype=torch.long)
        return y, probs_tensor, actions_tensor

    def extract_controller_input(self, text: str, keep_tags: bool = False) -> str:
        replacement = "<information></information>" if keep_tags else ""
        return re.sub(r"<information>.*?</information>", replacement, text, flags=re.DOTALL)
