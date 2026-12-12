"""The prompt template is hashed. Probes are valid only for that hash.

The current scene is part of the hashed template (frozen for Phase 1, before any probe is
fit). The rendered text is byte-for-byte what adapter v0 saw: the Phase 0 code appended
`Current observation:` after the template, plan and hint, and the template now carries that
line at the same place, after an `{extras}` slot that holds the plan and hint.
"""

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
{extras}Current observation:
{observation}
"""

REFLECT_INSTRUCTION = (
    "Restate the goal in one sentence. List the places you have not checked yet. "
    "Propose the next three actions. Be brief."
)

HINDSIGHT_HINT = (
    "Note: at this point the action {bad_action} did not work. Try something different."
)

TEMPLATE_HASH = sha256_text(TEMPLATE)

# Templates whose rendered prompt is byte-for-byte the current one. Adapter v0 (FROZEN.json)
# records the Phase 0 hash: same text, with the scene appended outside the template.
V0_TEMPLATE_HASH = "95b98f35ae201408f9316fa6361ed8b7652c816f2f4e9ca4d5d5af52bd1bbc38"
RENDER_EQUIVALENT_HASHES = frozenset({TEMPLATE_HASH, V0_TEMPLATE_HASH})


def render_prompt(ctx: Context) -> str:
    """The exact text the policy sends as the user turn. The scene is always in it."""
    skills = "\n".join(ctx.skills) if ctx.skills else "(none)"
    extras = ""
    if ctx.plan:
        extras += f"Plan:\n{ctx.plan}\n"
    if ctx.hint:
        extras += ctx.hint + "\n"
    return TEMPLATE.format(
        task=ctx.task,
        skills_block=skills,
        history=ctx.render_history(),
        extras=extras,
        observation=ctx.world_observation(),
    )


def build_prompt(ctx: Context, scene_in_prompt: bool = True) -> str:
    """Kept for the Phase 0 callers. Same text as `render_prompt`.

    The scene used to be appended outside the hashed template; it is now inside it, so a
    prompt without the scene no longer exists.
    """
    if not scene_in_prompt:
        raise ValueError("the current scene is part of the hashed template; it cannot be off")
    return render_prompt(ctx)
