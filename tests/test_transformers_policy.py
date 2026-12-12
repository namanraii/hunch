"""Pure parts of the GPU policy run everywhere. The model test runs only with torch."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from hunch.agent.heuristic import DUMMY_ACTION, gut_layers, parse_reply
from hunch.types import Context


def test_import_does_not_pull_torch() -> None:
    assert "hunch.agent.heuristic" in sys.modules
    if "torch" in sys.modules:
        pytest.skip("torch already imported by another test")
    assert "transformers" not in sys.modules


def test_gut_layers() -> None:
    assert gut_layers(28) == [14, 18, 22, 25]
    assert gut_layers(24) == [12, 15, 19, 21]
    for depth in (2, 12, 36):
        layers = gut_layers(depth)
        assert all(1 <= layer <= depth for layer in layers)
        assert layers == sorted(layers)


def test_parse_reply_ok() -> None:
    text = "Thought: the apple is in the fridge.\nAction: go to fridge 1.\n"
    parsed = parse_reply(text)
    assert parsed.ok
    assert parsed.thought == "the apple is in the fridge."
    assert parsed.action == "go to fridge 1"
    assert parsed.action_span is not None
    start, end = parsed.action_span
    assert text[start:end] == "go to fridge 1"


def test_parse_reply_variants() -> None:
    assert parse_reply("**Action:** `open drawer 2`").action == "open drawer 2"
    assert parse_reply("thought: hm\naction: look").action == "look"


@pytest.mark.parametrize("text", ["", "Thought: no idea", "Action:   ", "go to fridge 1"])
def test_parse_reply_failure(text: str) -> None:
    parsed = parse_reply(text)
    assert not parsed.ok
    assert parsed.action == DUMMY_ACTION
    assert parsed.action_span is None


def test_tiny_model_hidden_states() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from hunch.agent.heuristic import TransformersPolicy

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen tokenizer not cached locally")
    tokenizer.padding_side = "left"
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(config).eval()
    policy = TransformersPolicy(
        "tiny", model=model, tokenizer=tokenizer, max_new_tokens=8, greedy=True
    )
    ctx = Context(
        task="put a mug in the sink",
        task_type="pick_and_place",
        window=8,
        observation="You are in a room.",
        initial_observation="You are in a room.",
    )
    policy.set_episode(0)
    result = policy.act(ctx)
    assert result.hidden is not None
    assert result.hidden.shape == (32 * len(policy.layers),)
    assert np.isfinite(result.hidden).all()
    assert result.tokens_out >= 1 and result.tokens_in > 10
    assert policy.stats.calls == 1
    assert policy.stats.parse_failures == (0 if policy.last_parse_ok else 1)
    batch = policy.act_batch([ctx, ctx])
    assert len(batch) == 2
    np.testing.assert_allclose(batch[0].hidden, batch[1].hidden, rtol=1e-4, atol=1e-5)
    assert policy.embed_action(ctx, "go to sink 1").shape == (32 * len(policy.layers),)


def test_parse_reply_piped_template_copy() -> None:
    parsed = parse_reply("Thought: go\nAction: go to countertop 1 | open fridge 1 | look")
    assert parsed.ok and parsed.piped
    assert parsed.action == "go to countertop 1"
    assert not parse_reply("Action: look").piped


def test_left_padded_batch_matches_single_item_hidden_states() -> None:
    """The C0 collector runs batch 8. Pre-action features for a row of a left-padded batch
    must equal the same prompt run alone (decision token = last prompt position)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from hunch.agent.heuristic import TransformersPolicy

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen tokenizer not cached locally")
    tokenizer.padding_side = "left"
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(config).eval()
    policy = TransformersPolicy(
        "tiny", model=model, tokenizer=tokenizer, max_new_tokens=6, greedy=True
    )
    short = Context(
        task="put a mug in the sink",
        task_type="pick_and_place",
        window=8,
        observation="You are in a room.",
        initial_observation="You are in a room.",
    )
    long = Context(
        task="heat some egg and put it in the garbagecan",
        task_type="pick_heat_then_place_in_recep",
        window=8,
        observation="You are in the middle of a room. You see a cabinet 1, a fridge 1.",
        initial_observation="You are in the middle of a room.",
    )
    for index in range(5):
        long.append(f"go to cabinet {index + 1}", f"You arrive at cabinet {index + 1}.")
    lengths = [
        len(tokenizer(policy.chat_text(policy.prompt_for(c)))["input_ids"]) for c in (short, long)
    ]
    assert lengths[0] < lengths[1]  # so the short row really is left-padded
    inputs = policy._encode([policy.prompt_for(short), policy.prompt_for(long)])
    assert bool(inputs["attention_mask"][:, -1].all())  # last position is real for every row
    assert int(inputs["attention_mask"][0, 0]) == 0
    batch = policy.act_batch([short, long, short])
    alone = [policy.act(short), policy.act(long)]
    for got, want in ((batch[0], alone[0]), (batch[1], alone[1]), (batch[2], alone[0])):
        assert got.hidden is not None and want.hidden is not None
        assert got.hidden.shape == (32 * len(policy.layers),)
        np.testing.assert_allclose(got.hidden, want.hidden, rtol=1e-4, atol=1e-4)
        assert got.action == want.action
    assert not np.allclose(batch[0].hidden, batch[1].hidden)
