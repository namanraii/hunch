from hunch.config import WakeCfg
from hunch.types import Risk
from hunch.wake.controller import Controller


def _controller(levels: list[int], cooldown: int = 2, budget: int = 6) -> Controller:
    return Controller(
        WakeCfg(
            levels=levels,
            cooldown=cooldown,
            budget_per_episode=budget,
            tau_on={"l1": 0.45, "l2": 0.60, "l3": 0.70},
            tau_off={"l1": 0.35, "l2": 0.50, "l3": 0.55},
        )
    )


def test_hysteresis_cooldown_and_budget() -> None:
    controller = _controller([1], cooldown=2, budget=2)
    assert controller.decide(Risk(0.50, 0.0, 0.0)).level == 1
    assert controller.decide(Risk(0.50, 0.0, 0.0)).reason == "cooldown"
    assert controller.decide(Risk(0.50, 0.0, 0.0)).reason == "cooldown"
    assert controller.decide(Risk(0.40, 0.0, 0.0)).level == 1
    assert controller.decide(Risk(0.40, 0.0, 0.0)).reason == "cooldown"
    assert controller.decide(Risk(0.40, 0.0, 0.0)).reason == "cooldown"
    assert controller.decide(Risk(0.20, 0.0, 0.0)).reason == "calm"


def test_budget_blocks_a_hot_latch() -> None:
    controller = _controller([1], cooldown=0, budget=1)
    assert controller.decide(Risk(0.9, 0.0, 0.0)).level == 1
    assert controller.decide(Risk(0.9, 0.0, 0.0)).reason == "budget"


def test_disabled_level_does_not_fire() -> None:
    controller = _controller([2])
    assert controller.decide(Risk(0.99, 0.1, 0.0)).reason == "calm"
    assert controller.decide(Risk(0.0, 0.9, 0.0)).level == 2


def test_loop_risk_outranks_failure_risk() -> None:
    controller = _controller([1, 3], cooldown=0)
    assert controller.decide(Risk(0.9, 0.0, 0.9)).level == 3
