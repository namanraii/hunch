from hunch.memory.abstraction import majority_template, mine_pitfalls, templatize
from hunch.memory.skill_store import Skill, SkillStore, skill_id_for


def _skill(name: str, steps: list[str], task_type: str = "heat") -> Skill:
    return Skill(
        id=skill_id_for(task_type, steps),
        name=name,
        task_type=task_type,
        trigger_text="When the task is heat.",
        preconditions="The object is somewhere in the house.",
        steps=steps,
        pitfalls=["Open closed receptacles before taking."],
        evidence_episode_ids=["ep"],
        created_cycle=0,
        last_used_cycle=0,
        uses=0,
        successes_when_used=0,
        utility_ema=0.5,
        status="candidate",
    )


def test_templates_and_pitfalls() -> None:
    assert templatize("take apple 1 from fridge 1") == "take OBJ from RECEPTACLE"
    template = majority_template(
        [
            ["go to fridge 1", "go to microwave 1", "take apple 1 from microwave 1"],
            ["go to countertop 1", "go to sinkbasin 1", "take mug 1 from sinkbasin 1"],
        ]
    )
    assert template[0] == "go to RECEPTACLE"
    assert "take OBJ from RECEPTACLE" in template
    assert mine_pitfalls(["take apple 1 from fridge 1"]) == [
        "Open closed receptacles before taking."
    ]


def test_library_merges_caps_and_stays_inside_the_token_budget(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = SkillStore(tmp_path / "skills.sqlite")
    try:
        first = _skill("Heat then place", ["go to RECEPTACLE", "take OBJ from RECEPTACLE"])
        second = _skill("Heat then place", ["go to RECEPTACLE", "take OBJ from RECEPTACLE"])
        second.evidence_episode_ids = ["other"]
        assert store.add(first) == store.add(second, merge_cosine=0.88)
        assert store.count_open() == 1
        long = _skill(
            "Verbose",
            ["step " + ("token " * 30) for _ in range(5)],
            task_type="clean",
        )
        long.id = skill_id_for("clean", long.steps)
        store.add(long, merge_cosine=1.1)
        injected = store.retrieve("clean the mug", k=5, task_type="clean", token_cap=8)
        assert injected == []
        for index in range(3):
            extra = _skill(f"extra {index}", [f"step {index} only"], task_type=f"type{index}")
            extra.id = f"sk_extra_{index}"
            extra.uses = 5
            extra.utility_ema = 0.01 * index
            store.add(extra, merge_cosine=1.1)
        store.decay_and_cap(cycle=1, decay=1.0, min_uses=3, cap=2)
        assert store.count_open() <= 2
        store.export_markdown(tmp_path / "pages")
        assert list((tmp_path / "pages").glob("*.md"))
    finally:
        store.close()
