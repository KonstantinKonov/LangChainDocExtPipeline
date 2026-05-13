from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# Approximate input+output blended rate per 1M tokens (USD).
# Used only for cost estimation — not billing.
_COST_PER_1M: dict[str, float] = {
    "google/gemini-3.1-flash-lite": 0.10,
    "qwen/qwen3.6-flash": 0.08,
    "qwen/qwen3-embedding-8b": 0.02,
    "anthropic/claude-sonnet-4.6": 3.00,
    "anthropic/claude-opus-4.7": 15.00,
}
_DEFAULT_COST_PER_1M = 0.50


def estimate_cost_usd(model: str, total_tokens: int) -> float:
    rate = _COST_PER_1M.get(model, _DEFAULT_COST_PER_1M)
    return round(total_tokens * rate / 1_000_000, 6)


class TokenUsageCallback(BaseCallbackHandler):
    """Accumulates token usage across all LLM calls within a single chain run."""

    def __init__(self) -> None:
        super().__init__()
        self.total_tokens: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.model_name: str = ""

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        if not response.llm_output:
            return
        usage = response.llm_output.get("token_usage", {})
        self.total_tokens += usage.get("total_tokens", 0)
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        if not self.model_name:
            self.model_name = response.llm_output.get("model_name", "")

    @property
    def cost_usd(self) -> float:
        return estimate_cost_usd(self.model_name, self.total_tokens)
