# Summary

The goal of this application is to make some testing using Langchain, Anthropic, and Llama.

## Common Setup

1. Use the environment example file `.env.example` to create the final version `.env` with your API Key.
1. Initiate the project `uv sync`

## Llama Setup

Start Ollama and download the model set in `OLLAMA_MODEL` (in `.env`, default `llama3.2`):

```sh
docker compose up -d
```

The `ollama-pull` service downloads the model and then exits. The `ollama` service
reports `healthy` only once the model is available. To check or follow progress:

```sh
docker compose ps
docker compose logs -f ollama-pull
```

To block until the model is ready, use `docker compose up -d --wait` instead. Then
run the exercises:

```sh
LLM_PROVIDER=ollama uv run phase1_exercises.py
```

Ollama listens at `http://localhost:11434`. Compose stores downloaded models in a
project-scoped volume, which persists after `docker compose down`, so only the first
start downloads the model.

## Execute the application

To execute phase 1: `uv run phase1_exercises.py`
Using Bash to run an especific version

- Llama: `LLM_PROVIDER=ollama uv run phase1_exercises.py`
- Anthropic: `LLM_PROVIDER=anthropic uv run phase1_exercises.py`
