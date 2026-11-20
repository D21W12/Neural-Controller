import vllm


# Some random test code
if __name__ == '__main__':
    llm = vllm.LLM(model="Qwen/Qwen3-8B")
    print(llm.generate(["Hello my name is"])[0].text)