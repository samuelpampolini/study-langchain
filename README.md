# Summary

The goal of this application is to make some testing using Langchain, Anthropic, and Llama.

## Common Setup

1. Use the environment example file `.env.example` to create the final version `.env` with your API Key.
1. Initiate the project `uv sync`

## Llama Setup

Start Ollama, download the project's default model, and run the exercises.

```sh
docker compose up --wait
docker compose exec ollama ollama pull llama3.2
LLM_PROVIDER=ollama uv run phase1_exercises.py
```

Ollama listens at `http://localhost:11434`. Compose stores downloaded models in a
project-scoped volume, which persists after `docker compose down`.

## Execute the application

To execute phase 1: `uv run phase1_exercises.py`
Using Bash to run an especific version

- Llama: `LLM_PROVIDER=ollama uv run phase1_exercises.py`
- Anthropic: `LLM_PROVIDER=anthropic uv run phase1_exercises.py`
