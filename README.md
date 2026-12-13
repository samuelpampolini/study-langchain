# Summary

The goal of this application is to make some testing using Langchain, Anthropic, and Llama.

## Common Setup

1. Use the environment example file `.env.example` to create the final version `.env` with your API Key.
1. Initiate the project `uv sync`

## Llama Setup

To run a docker container for this test execute:
`docker run -d --name ollama -v ollama_data:/root/.ollama -p 11434:11434 ollama/ollama && docker exec -it ollama ollama pull llama3.2`

## Execute the application

To execute phase 1: `uv run phase1_exercises.py`
Using Bash to run an especific version

- Llama: `LLM_PROVIDER=ollama uv run phase1_exercises.py`
- Anthropic: `LLM_PROVIDER=anthropic uv run phase1_exercises.py`
