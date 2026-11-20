import vllm


# Some random test code
if __name__ == '__main__':
    # For multi-gpu, set LLM(tensor_parallel_size=n)
    # For dtype, we can set dtype=float16 for example
    # We can quantize with awq, gptq, and fp8 if we need more memory
    # Other than that, we just instantiate the LLM and feed the prompt, but probably
    # should keep LLM responses and put those in specific blocks combined with different
    # blocks for retrieved documents and stuff, feeding these back to the model each time
    # to keep context
    # Probably write a stateful LLM class
    llm = vllm.LLM(model="Qwen/Qwen3-8B")
    print(llm.generate(["Hello my name is"])[0].text)