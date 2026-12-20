"""Tracing set-up, shared by the API and the eval scripts (Phase 7)."""
import logging
import os

logger = logging.getLogger(__name__)


def configure_tracing(settings) -> None:
    """Switch LangSmith tracing on or off (Phase 7).

    LangChain reads LANGSMITH_* from os.environ, but pydantic-settings reads
    .env WITHOUT exporting it to os.environ, so we copy the values over here.
    Traces contain the MASKED text the model saw (Phase 6), never raw PII.
    """
    if settings.langsmith_tracing and settings.langsmith_api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        logger.info("LangSmith tracing ON (project %s)", settings.langsmith_project)
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
