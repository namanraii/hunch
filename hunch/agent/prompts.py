"""The prompt template is hashed. Probes are valid only for that hash."""

from __future__ import annotations

from hunch.textutil import sha256_text
from hunch.types import Context

TEMPLATE = """You are an agent in a household text world. Goal: {task}
Skills you may use:
{skills_block}
Recent history:
{history}
Reply with one line of thought and one action in this format:
Thought: <short reasoning>
Action: <one command, for example: go to countertop 1 | take apple 1 from countertop 1 |
open fridge 1 | heat apple 1 with microwave 1 | put apple 1 in/on countertop 1>
"""

REFLECT_INSTRUCTION = (
    "Restate the goal in one sentence. List the places you have not checked yet. "
    "Propose the next three actions. Be brief."
)

HINDSIGHT_HINT = (
    "Note: at this point the action {bad_action} did not work. Try something different."
)

TEMPLATE_HASH = sha256_text(TEMPLATE)


def render_prompt(ctx: Context) -> str:
    skills = "\n".join(ctx.skills) if ctx.skills else "(none)"
    text = TEMPLATE.format(task=ctx.task, skills_block=skills, history=ctx.render_history())
    if ctx.plan:
        text += f"Plan:\n{ctx.plan}\n"
    if ctx.hint:
        text += ctx.hint + "\n"
    return text
