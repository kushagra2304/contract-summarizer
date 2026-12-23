"""One factory that builds the chat model every chain uses.

WHY: chains should not know or care which provider runs the model. Business code
asks for "the LLM"; this file decides Hugging Face vs Groq vs OpenAI, adds retries,
timeouts and an optional fallback. Swapping providers becomes a .env change
(provider abstraction, Day 18).
"""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from app.config import Settings, get_settings
from app.reliability import CircuitBreaker


def _build_chat_model(provider: str, model: str, settings: Settings) -> BaseChatModel:
    """Create one raw chat model for a provider."""
    if provider == "huggingface":
        # Imported here so other providers don't require this package.
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        token = settings.huggingfacehub_api_token
        if token is None:
            raise RuntimeError("HUGGINGFACEHUB_API_TOKEN is missing. Add it to your .env file.")

        greedy = settings.temperature == 0
        endpoint = HuggingFaceEndpoint(
            repo_id=model,
            max_new_tokens=settings.max_new_tokens,
            # Hugging Face text generation rejects temperature=0, so "temperature 0"
            # is expressed the way the server understands it: sampling switched off
            # (do_sample=False) = greedy decoding. Same idea, different API spelling.
            temperature=None if greedy else settings.temperature,
            do_sample=not greedy,
            timeout=settings.request_timeout_s,
            huggingfacehub_api_token=token.get_secret_value(),
        )
        # ChatHuggingFace wraps the raw text endpoint so it accepts chat messages
        # (system/user) and applies the model's own chat template.
        return ChatHuggingFace(llm=endpoint)

    # Every other provider goes through LangChain's generic factory, e.g.
    # provider="groq" (pip install langchain-groq, GROQ_API_KEY in .env)
    # provider="openai" (pip install langchain-openai, OPENAI_API_KEY in .env).
    # These clients have built-in retries with backoff, so we pass max_retries.
    from langchain.chat_models import init_chat_model

    extra = {}
    if provider == "groq" and "gpt-oss" in model:
        # A reasoning model: "low" keeps answers fast and saves token quota.
        extra["reasoning_effort"] = "low"

    return init_chat_model(
        model,
        model_provider=provider,
        temperature=settings.temperature,
        max_tokens=settings.max_new_tokens,
        timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
        **extra,
    )


def _with_retry(model: BaseChatModel, provider: str, settings: Settings) -> Runnable:
    """Add retries with exponential backoff + jitter where the client lacks them.

    WHY: hosted endpoints often return temporary 429 (rate limit) / 503 (loading,
    overloaded) errors. Retrying after 1s, 2s, 4s... with random jitter usually
    succeeds and avoids every client retrying at the same instant (Day 17).
    The HF endpoint client has no retry option, so we use LangChain's
    Runnable.with_retry. Other providers already retry internally (see above).
    """
    if provider != "huggingface" or settings.max_retries == 0:
        return model
    return model.with_retry(
        stop_after_attempt=settings.max_retries + 1,  # first try + retries
        wait_exponential_jitter=True,
    )


_BREAKERS: dict[str, CircuitBreaker] = {}


def breaker_for(provider: str, model: str) -> CircuitBreaker:
    """One circuit breaker per provider/model, shared by every chain (Phase 8)."""
    key = f"{provider}/{model}"
    if key not in _BREAKERS:
        s = get_settings()
        _BREAKERS[key] = CircuitBreaker(key, s.circuit_failure_threshold, s.circuit_reset_s)
    return _BREAKERS[key]


def guard(runnable: Runnable, breaker: CircuitBreaker) -> Runnable:
    """Wrap a model so every call goes through the circuit breaker.

    Order matters: guard(retry(model)). One FAILED REQUEST (after all its
    retries) counts as one failure; when the breaker is open the call fails at
    once with CircuitOpenError, which .with_fallbacks() catches -> fallback.
    """
    def call(inputs, config: RunnableConfig):
        breaker.before_call()
        try:
            out = runnable.invoke(inputs, config)
        except Exception:
            breaker.record_failure()
            raise
        breaker.record_success()
        return out

    async def acall(inputs, config: RunnableConfig):
        breaker.before_call()
        try:
            out = await runnable.ainvoke(inputs, config)
        except Exception:
            breaker.record_failure()
            raise
        breaker.record_success()
        return out

    return RunnableLambda(call, afunc=acall, name=f"breaker[{breaker.name}]")


def get_llm() -> Runnable:
    """Return the model chains should use: primary (+ retries) and optional fallback.

    WHY a fallback: if the primary provider is down or rate-limited even after
    retries, the same request is tried on a different model instead of failing
    (Day 18). It is only added when FALLBACK_PROVIDER and FALLBACK_MODEL are set.

    Note: the returned object is a Runnable for text chains (prompt | llm | parser).
    Phase 3 and 5 need .with_structured_output(), which must be called on the raw
    chat model before retries/fallbacks are wrapped around it; that is why
    get_chat_model() is exposed separately.
    """
    s = get_settings()
    primary = _with_retry(_build_chat_model(s.primary_provider, s.primary_model, s), s.primary_provider, s)
    primary = guard(primary, breaker_for(s.primary_provider, s.primary_model))

    if s.has_fallback:
        fallback = _with_retry(
            _build_chat_model(s.fallback_provider, s.fallback_model, s), s.fallback_provider, s
        )
        return primary.with_fallbacks([fallback])
    return primary


def get_chat_model() -> BaseChatModel:
    """The raw primary chat model, for features added in later phases."""
    s = get_settings()
    return _build_chat_model(s.primary_provider, s.primary_model, s)
