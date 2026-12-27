"""Which agent gave this answer? A name and the settings behind it, for MLflow's "Agent versions" page.

    langchain-gpt-5-6-luna-a1b2c3d                    the code and prompts of commit a1b2c3d
    langchain-gpt-5-6-luna-a1b2c3d-changed-9f8e7d     that commit, plus changes not committed yet

Only what makes up the agent counts: its code, its prompts, its libraries and the store's
data. A changed test or document does not make an agent "changed".

Settings of a test, such as which cases were run, belong to the run and are not here.
"""

import re
import subprocess
from functools import cache
from hashlib import sha256
from importlib.metadata import version as installed
from pathlib import Path
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from . import claude_check, verifier

ROOT = Path(__file__).resolve().parents[2]
PARTS = ["src", "requirements.txt", "data/tau_retail/db.json", "data/tau_retail/policy.md"]
MODEL_SETTINGS = ["reasoning_effort", "temperature", "top_p", "max_tokens", "seed"]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _hash(*texts: str) -> str:
    return sha256("\0".join(texts).encode()).hexdigest()[:12]


@cache  # the code that runs is the code there was when the program started
def _code() -> tuple[str, str, str]:
    """Commit, branch, and a hash of the changes to the agent's code since that commit ("" if none)."""
    new_files = _git("ls-files", "--others", "--exclude-standard", "--", *PARTS).splitlines()
    changes = [_git("diff", "HEAD", "--", *PARTS), *(f + (ROOT / f).read_text(errors="replace") for f in new_files)]
    return (_git("rev-parse", "HEAD").strip() or "unknown", _git("branch", "--show-current").strip() or "none",
            _hash(*changes) if any(changes) else "")


@cache
def _committed(prompt: str) -> str:
    return _git("show", f"HEAD:prompts/{prompt}")


def describe(
    framework: str, model: BaseChatModel, tools: list[BaseTool], prompts: dict[str, str], step_limit: int,
) -> tuple[str, dict[str, str]]:
    """The version's name and its settings. `prompts` holds the text in use, by file name."""
    commit, branch, code_changes = _code()
    # The improvement loop tries out prompts from a folder of its own, so the text is compared, not the file.
    changed = [name for name, text in prompts.items() if text != _committed(name)]
    model_name = getattr(model, "model_name", None) or getattr(model, "model", None) or model._llm_type
    # MLflow refuses these characters in a name, the dot of gpt-5.6 included.
    name = re.sub(r"""[/:.%"']""", "-", f"{framework}-{model_name}-{commit[:7]}")
    if code_changes or changed:
        name += f"-changed-{_hash(code_changes, *prompts.values())[:6]}"
    params = {
        "framework": framework,
        "framework_version": installed(framework),
        "model": model_name,
        "planner_model": model_name,  # one model does both
        # Only the host: an address can hold a password.
        "model_host": urlsplit(getattr(model, "openai_api_base", None) or "").hostname or "default",
        **{k: str(v) for k in MODEL_SETTINGS if (v := getattr(model, k, None)) is not None},
        "git_commit": commit,
        "git_branch": branch,
        "uncommitted_changes": ", ".join((["code"] if code_changes else []) + changed) or "none",
        **{f"prompt_{n.removesuffix('.md')}": _hash(text) for n, text in prompts.items()},
        "tools": ", ".join(t.name for t in tools),
        "tools_hash": _hash(*(str(convert_to_openai_tool(t)) for t in tools)),  # their descriptions steer the model too
        "step_limit": str(step_limit),
        "verifier": verifier.mode() + (f" ({claude_check.MODEL})" if verifier.mode() == "claude" else ""),
    }
    return name, params
