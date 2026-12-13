import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

def get_llm(
    provider: str | None = None,
    model: str | None = None
) -> BaseChatModel:
    """Return a unified LangChain ChatModel backed by Anthropic or local Ollama."""
    active_provider = (provider or os.getenv("LLM_PROVIDER", "anthropic")).lower()

    if active_provider == "anthropic":
        model_name = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        return init_chat_model(
            model=f"anthropic:{model_name}"
        )

    if active_provider == "ollama":
        model_name = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return init_chat_model(
            model=f"ollama:{model_name}",
            base_url=base_url
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {active_provider}")