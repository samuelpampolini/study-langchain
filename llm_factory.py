import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

# Quick upgrade to llm_factory.py so it stays provider-agnostic:
def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    active_provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
    kwargs = {"temperature": temperature} if temperature is not None else {}

    if active_provider == "anthropic":
        model_name = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        return init_chat_model(model=f"anthropic:{model_name}", **kwargs)

    if active_provider == "ollama":
        model_name = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return init_chat_model(model=f"ollama:{model_name}", base_url=base_url, **kwargs)

    raise ValueError(f"Unsupported LLM_PROVIDER: {active_provider}")