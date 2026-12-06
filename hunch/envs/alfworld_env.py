"""ALFWorld adapter. The Phase 0 spike has not been run in this checkout."""

from __future__ import annotations

from hunch.types import Obs, StepResult


class AlfworldEnv:
    """Raises on construction so a research config cannot silently run the mock."""

    def __init__(self) -> None:
        raise RuntimeError(
            "ALFWorld is not installed in this checkout. The CPU pipeline uses "
            "env.kind=mock. Wiring the text environment is the Phase 0 spike: "
            "install ALFWorld, confirm prefix replay on 100 games, then implement reset/step."
        )

    def reset(self, game_id: str) -> Obs:
        raise RuntimeError(game_id)

    def step(self, action: str) -> StepResult:
        raise RuntimeError(action)

    def replay(self, game_id: str, actions: list[str]) -> Obs:
        raise RuntimeError((game_id, actions))
