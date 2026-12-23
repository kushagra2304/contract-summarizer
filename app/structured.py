"""Get validated Pydantic objects from any chat model (Day 16 and Day 18).

Phases 3 and 5 need structured answers (an Answer with citations, a risk report
with categories), not free text. There are two ways to get them:

1. NATIVE structured output: providers with tool calling / JSON-schema support
   (OpenAI, Anthropic, Groq, Google, Mistral API...) fill a schema directly:
   chat_model.with_structured_output(Schema). Most reliable.
2. PROMPTED JSON: for models without that support (such as those on the
   Hugging Face text endpoint), we put the JSON schema in the prompt, parse
   the reply with PydanticOutputParser, and if it is invalid we send the error
   back and ask again ("repair retry").

build_structured_chain() picks the right way from settings, so chains don't
care which provider runs them. Either way the result is a validated Pydantic
object - or an exception the caller handles.
"""
import logging
from typing import TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from app.config import get_settings
from app.llm import _build_chat_model, breaker_for, get_llm, guard

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Providers whose LangChain integration supports .with_structured_output via
# tool calling or JSON schema. Hugging Face's text endpoint is not one of them.
NATIVE_STRUCTURED = {"openai", "anthropic", "groq", "google_genai", "mistralai", "fireworks", "together", "ollama"}

NATIVE_INSTRUCTIONS = "Respond by filling in the requested structure."


def _supports_native(provider: str | None) -> bool:
    return bool(provider) and provider in NATIVE_STRUCTURED


def _structured_model(provider: str, model: str, schema: type[T], s) -> Runnable:
    # Groq: its gpt-oss models often call a tool under the wrong name, which
    # Groq rejects (400). JSON-schema mode constrains the output directly.
    kwargs = {"method": "json_schema"} if provider == "groq" else {}
    return _build_chat_model(provider, model, s).with_structured_output(schema, **kwargs)


def build_structured_chain(
    prompt: ChatPromptTemplate,
    schema: type[T],
    repair_attempts: int = 1,
) -> Runnable:
    """Return a Runnable: input dict -> instance of `schema`.

    The prompt must contain a "{format_instructions}" variable (as its own
    system message, see with_format_instructions); it is filled here.
    """
    s = get_settings()
    if _supports_native(s.primary_provider):
        model = guard(_structured_model(s.primary_provider, s.primary_model, schema, s),
                      breaker_for(s.primary_provider, s.primary_model))
        chain = prompt.partial(format_instructions=NATIVE_INSTRUCTIONS) | model
        if s.has_fallback and _supports_native(s.fallback_provider):
            fallback = _structured_model(s.fallback_provider, s.fallback_model, schema, s)
            chain = chain.with_fallbacks([prompt.partial(format_instructions=NATIVE_INSTRUCTIONS) | fallback])
        return chain

    # Prompted JSON + parse + repair retry.
    parser = PydanticOutputParser(pydantic_object=schema)
    filled = prompt.partial(format_instructions=parser.get_format_instructions())
    llm = get_llm()   # includes retries, timeouts and the optional fallback

    async def run(inputs: dict) -> T:
        messages = (await filled.ainvoke(inputs)).to_messages()
        for attempt in range(repair_attempts + 1):
            reply: AIMessage = await llm.ainvoke(messages)
            try:
                # parse() also accepts JSON wrapped in ```json fences.
                return parser.parse(reply.text())
            except OutputParserException as exc:
                if attempt == repair_attempts:
                    raise
                logger.info("Invalid structured output (attempt %d), asking again: %s", attempt + 1, str(exc)[:200])
                # Repair retry: show the model its own reply and the exact error.
                messages = messages + [
                    reply,
                    HumanMessage(content=(
                        f"Your reply was not valid for the required format. Error: {str(exc)[:500]}\n"
                        "Reply again with ONLY the corrected JSON object, nothing else."
                    )),
                ]
        raise RuntimeError("unreachable")

    return RunnableLambda(run, name=f"structured_{schema.__name__}")


def with_format_instructions(system_prompt: str, human_template: str) -> ChatPromptTemplate:
    """Build a chat prompt with a separate system message for format instructions.

    WHY a separate message: prompt files must not contain { } (they would be
    read as template variables), but JSON schemas are full of braces. Passing
    the schema as a *value* of {format_instructions} avoids that problem.
    """
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("system", "{format_instructions}"),
        ("human", human_template),
    ])
