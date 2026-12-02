# Retrieval-aware Neural Controller for Deep Research Agents

> This repository contains the source code of a research project for the course Information Retrieval at Radboud University.
> The source code written in the repository is written by Daan Wichmann, Ella Kemperman and Loe Beerthuizen.

This project builds on research by Heydar et al. (2026), by replacing the controller with a task-specific BERT-based controller with a custom classification head,
trained using the REINFORCE algorithm. This repository implements the Search-R1 algorithm using vLLM for efficient inference.

## Installation (CUDA support)

1. ```uv sync```
2. ```uv pip install vllm --torch-backend auto```