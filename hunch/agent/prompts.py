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
Action: <one command, for example: go to countertop 1>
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


def build_prompt(ctx: Context, scene_in_prompt: bool = True) -> str:
    """The exact text the policy sends as the user turn.

    The hashed template shows task, skills and history only, so the starting room is absent
    at step 0. `scene_in_prompt` appends the current scene after the rendered template. The
    baseline, the warm-start SFT data, and the re-measure all go through this one function.
    """
    text = render_prompt(ctx)
    if scene_in_prompt:
        text += f"Current observation:\n{ctx.world_observation()}\n"
    return text
