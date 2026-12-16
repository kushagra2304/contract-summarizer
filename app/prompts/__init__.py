"""Load prompt text from versioned .md files in this folder.

WHY prompts live in files, not inside Python strings:
- You can read and diff a prompt change in Git like any other change.
- The file name carries a version (risk_v1.md -> risk_v2.md), so later you can
  log which prompt produced which answer and evaluate v2 before switching (Day 16).

Note: these files are used as the *system* message of a ChatPromptTemplate, so
curly braces { } inside them would be read as template variables. Avoid braces
in prompt files, or double them ({{ }}) if you really need one.
"""
from functools import lru_cache
from pathlib import Path

# Path(__file__).parent = this folder, wherever the app is started from.
# A plain open("app/prompts/x.md") would break when run from another directory.
PROMPT_DIR = Path(__file__).parent


@lru_cache
def load_prompt(name: str) -> str:
    """Return the text of prompts/<name>.md, e.g. load_prompt("risk_v1")."""
    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()
