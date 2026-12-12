"""Perfect search policy for the mock household, with a per-episode failure coin.

This is not the research model. It exists so the wake/sleep machinery can run on CPU.
`failure_prob` is the knob the mock trainer moves. Zero never fails. One always fails.
"""

from __future__ import annotations

import importlib
import random
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hunch.agent.prompts import REFLECT_INSTRUCTION, build_prompt, render_prompt
from hunch.envs.household import (
    OPENABLE,
    PREP_PLACE,
    PREP_TAG,
    PREP_VERB,
    RECEPTACLES,
)
from hunch.textutil import hash_embed
from hunch.types import NOOP_OBSERVATION, ActResult, Context

_OBS_RE = re.compile(
    r"^You are at (?P<loc>.+?)\. You see (?P<see>.+?)\. You are holding (?P<hold>.+?)\."
    r"(?: (?P<door>.+?) is (?P<state>open|closed)\.)?$"
)
_ITEM_RE = re.compile(r"^([a-z]+ \d+)(?: \(([^)]+)\))?$")
_GOAL_EXAMINE = re.compile(r"^look at ([a-z]+ \d+)$")
_GOAL_TWO = re.compile(r"^put ([a-z]+ \d+) and ([a-z]+ \d+) in/on ([a-z]+ \d+)$")
_GOAL_PREP = re.compile(r"^(heat|cool|clean) ([a-z]+ \d+) and put it in/on ([a-z]+ \d+)$")
_GOAL_PUT = re.compile(r"^put ([a-z]+ \d+) in/on ([a-z]+ \d+)$")


@dataclass(frozen=True)
class Goal:
    kind: str
    objects: tuple[str, ...]
    dest: str | None
    prep: str | None


@dataclass(frozen=True)
class ObsView:
    location: str
    visible: dict[str, frozenset[str]]
    holding: str | None
    holding_tags: frozenset[str]
    door_open: bool | None


def _split_items(text: str) -> list[str]:
    if text.strip() == "nothing":
        return []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
            buf.append(char)
        elif char == ")":
            depth -= 1
            buf.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(char)
    if buf:
        parts.append("".join(buf).strip())
    return [part for part in parts if part]


def _parse_item(chunk: str) -> tuple[str, frozenset[str]]:
    match = _ITEM_RE.fullmatch(chunk.strip())
    if match is None:
        raise ValueError(f"cannot parse item {chunk!r}")
    tags: frozenset[str] = frozenset()
    if match.group(2):
        tags = frozenset(part.strip() for part in match.group(2).split(","))
    return match.group(1), tags


def parse_obs(text: str) -> ObsView:
    match = _OBS_RE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"cannot parse observation {text!r}")
    visible: dict[str, frozenset[str]] = {}
    for chunk in _split_items(match.group("see")):
        name, tags = _parse_item(chunk)
        visible[name] = tags
    hold = match.group("hold")
    holding: str | None
    holding_tags: frozenset[str]
    if hold == "nothing":
        holding = None
        holding_tags = frozenset()
    else:
        holding, holding_tags = _parse_item(hold)
    door = match.group("state")
    door_open = None if door is None else door == "open"
    return ObsView(
        location=match.group("loc"),
        visible=visible,
        holding=holding,
        holding_tags=holding_tags,
        door_open=door_open,
    )


def parse_goal(task: str) -> Goal:
    text = task.strip()
    match = _GOAL_EXAMINE.fullmatch(text)
    if match:
        return Goal("examine", (match.group(1),), None, None)
    match = _GOAL_TWO.fullmatch(text)
    if match:
        return Goal("pick_two", (match.group(1), match.group(2)), match.group(3), None)
    match = _GOAL_PREP.fullmatch(text)
    if match:
        return Goal(match.group(1), (match.group(2),), match.group(3), match.group(1))
    match = _GOAL_PUT.fullmatch(text)
    if match:
        return Goal("pick_and_place", (match.group(1),), match.group(2), None)
    raise ValueError(f"cannot parse goal {task!r}")


def _scene_texts(ctx: Context) -> list[str]:
    texts = [ctx.initial_observation]
    texts.extend(obs for _, obs in ctx.history if obs != NOOP_OBSERVATION)
    world = ctx.world_observation()
    if world not in texts:
        texts.append(world)
    return texts


def remembered_locations(ctx: Context) -> dict[str, str]:
    found: dict[str, str] = {}
    for text in _scene_texts(ctx):
        view = parse_obs(text)
        for obj in view.visible:
            found[obj] = view.location
        if view.holding:
            found[view.holding] = view.location
    return found


def explored_places(ctx: Context) -> set[str]:
    found: set[str] = set()
    for text in _scene_texts(ctx):
        view = parse_obs(text)
        if view.door_open is False:
            continue
        found.add(view.location)
    return found


def _next_place(location: str, explored: set[str]) -> str:
    for place in RECEPTACLES:
        if place not in explored and place != location:
            return place
    for place in RECEPTACLES:
        if place != location:
            return place
    return location


def _plan_find(obj: str, view: ObsView, memory: dict[str, str], explored: set[str]) -> str:
    if obj in view.visible:
        return f"take {obj} from {view.location}"
    remembered = memory.get(obj)
    if remembered and remembered != view.location:
        return f"go to {remembered}"
    if view.door_open is False:
        return f"open {view.location}"
    return f"go to {_next_place(view.location, explored)}"


def _plan_place(obj: str, dest: str, view: ObsView) -> str:
    if view.location != dest:
        return f"go to {dest}"
    if dest in OPENABLE and view.door_open is False:
        return f"open {dest}"
    return f"put {obj} in/on {dest}"


def _plan_prep(obj: str, prep: str, view: ObsView) -> str:
    place = PREP_PLACE[prep]
    if view.location != place:
        return f"go to {place}"
    if place in OPENABLE and view.door_open is False:
        return f"open {place}"
    return PREP_VERB[prep].format(obj=obj)


def _already_placed(ctx: Context, obj: str, dest: str) -> bool:
    target = f"put {obj} in/on {dest}"
    return any(action == target and obs != NOOP_OBSERVATION for action, obs in ctx.history)


def decide(ctx: Context) -> str:
    goal = parse_goal(ctx.task)
    view = parse_obs(ctx.world_observation())
    memory = remembered_locations(ctx)
    explored = explored_places(ctx)
    if view.holding and view.holding not in goal.objects:
        if view.door_open is False:
            return f"open {view.location}"
        return f"put {view.holding} in/on {view.location}"
    if goal.kind == "examine":
        obj = goal.objects[0]
        if obj in view.visible or view.holding == obj:
            return f"examine {obj}"
        return _plan_find(obj, view, memory, explored)
    if goal.kind == "pick_two":
        dest = goal.dest or "countertop 1"
        remaining = [obj for obj in goal.objects if not _already_placed(ctx, obj, dest)]
        if view.holding in remaining:
            return _plan_place(view.holding, dest, view)
        target = remaining[0] if remaining else goal.objects[0]
        return _plan_find(target, view, memory, explored)
    obj = goal.objects[0]
    dest = goal.dest or "countertop 1"
    if view.holding == obj:
        if goal.prep and PREP_TAG[goal.prep] not in view.holding_tags:
            return _plan_prep(obj, goal.prep, view)
        return _plan_place(obj, dest, view)
    return _plan_find(obj, view, memory, explored)


class HeuristicPolicy:
    def __init__(self, failure_prob: float, seed: int, feature_dim: int = 32) -> None:
        self.failure_prob = failure_prob
        self.seed = seed
        self.feature_dim = feature_dim
        self._rng = random.Random(seed)
        self._fail_episode = False

    def set_episode(self, seed: int) -> None:
        rng = random.Random(seed)
        self._fail_episode = rng.random() < self.failure_prob
        self._rng = random.Random(seed + 1)

    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult:
        action = "dance" if self._fail_episode else decide(ctx)
        thought = "Follow the goal."
        prompt = render_prompt(ctx)
        hidden = hash_embed(prompt, self.feature_dim) if want_hidden else None
        logprobs = [-0.2] * max(1, len(action.split()))
        return ActResult(
            thought=thought,
            action=action,
            hidden=hidden,
            tokens_in=token_count_prompt(prompt),
            tokens_out=len(thought.split()) + len(action.split()),
            logprobs=logprobs,
        )

    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]:
        drawn: list[ActResult] = []
        for _ in range(n):
            result = self.act(ctx)
            if not self._fail_episode and self._rng.random() < min(1.0, temperature) * 0.25:
                result = ActResult(
                    thought=result.thought,
                    action="dance",
                    hidden=result.hidden,
                    tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out,
                    logprobs=result.logprobs,
                )
            drawn.append(result)
        return drawn

    def embed_action(self, ctx: Context, action: str) -> np.ndarray:
        return hash_embed(render_prompt(ctx) + "\n" + action, self.feature_dim)

    def reflect(self, ctx: Context, max_tokens: int) -> str:
        text = f"Goal: {ctx.task}. Unchecked rooms remain. Next: {decide(ctx)}."
        words = text.split()
        if len(words) > max_tokens:
            return " ".join(words[:max_tokens])
        return text


def token_count_prompt(prompt: str) -> int:
    return len(prompt.split())


# --------------------------------------------------------------------------------------------
# GPU policy. torch / transformers / bitsandbytes are imported lazily so the CPU checkout and
# CI never need them. Hidden states come from the same `generate` call as the action.
# --------------------------------------------------------------------------------------------

DUMMY_ACTION = "noop"
LAYER_FRACTIONS = (0.5, 0.65, 0.8, 0.9)
_ACTION_LINE = re.compile(r"^\s*\**\s*action\s*\**\s*:\s*(?P<action>.*)$", re.IGNORECASE)
_THOUGHT_LINE = re.compile(r"^\s*\**\s*thought\s*\**\s*:\s*(?P<thought>.*)$", re.IGNORECASE)


def gut_layers(num_hidden_layers: int) -> list[int]:
    """Layers spread over 50-90% of depth. 28 layers -> [14, 18, 22, 25]; 24 -> [12, 15, 19, 21].

    Index i means the output of decoder block i, which is `hidden_states[i]` in transformers
    (index 0 is the embedding output).
    """
    if num_hidden_layers < 2:
        raise ValueError("need at least two layers")
    layers = sorted({max(1, int(frac * num_hidden_layers)) for frac in LAYER_FRACTIONS})
    return [min(layer, num_hidden_layers) for layer in layers]


@dataclass(frozen=True)
class Parsed:
    thought: str
    action: str
    ok: bool
    action_span: tuple[int, int] | None  # char span of the action inside the generated text
    piped: bool = False  # the model copied the template's "a | b | c" example list


def parse_reply(text: str) -> Parsed:
    """Read `Thought:` and `Action:`. A missing or empty action is a parse failure."""
    thought = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        tmatch = _THOUGHT_LINE.match(stripped)
        if tmatch and not thought:
            thought = tmatch.group("thought").strip()
        amatch = _ACTION_LINE.match(stripped)
        if amatch:
            raw = amatch.group("action")
            cleaned = raw.strip().strip("`\"'* ").rstrip(".").strip()
            piped = " | " in cleaned
            if piped:
                # The template lists example commands joined by " | ". Keep the first one.
                cleaned = cleaned.split(" | ", 1)[0].strip().rstrip(".").strip()
            if cleaned:
                start = offset + amatch.start("action") + max(raw.find(cleaned), 0)
                return Parsed(thought, cleaned, True, (start, start + len(cleaned)), piped)
        offset += len(line)
    return Parsed(thought, DUMMY_ACTION, False, None)


def load_model(
    name: str, quantize: bool = True, device_map: str | None = "auto", dtype: str = "float16"
) -> tuple[Any, Any]:
    """NF4 + double quant + fp16 compute on GPU. `quantize=False` is the CPU dry-run path."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict[str, Any] = {}
    if quantize:
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = device_map
    else:
        major = int(str(transformers.__version__).split(".")[0])
        kwargs["dtype" if major >= 5 else "torch_dtype"] = getattr(torch, dtype)
    model = transformers.AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model, tokenizer


def load_adapter_model(
    name: str, adapter_dir: str, quantize: bool = True, dtype: str = "float16"
) -> tuple[Any, Any]:
    """The one inference load path for a saved LoRA adapter.

    `load_model` (NF4, double quant, fp16 compute; embeddings, norms and lm_head stay fp16)
    plus `PeftModel.from_pretrained`, frozen, `eval()`, KV cache on. No
    `prepare_model_for_kbit_training`: that step casts every non-4-bit weight to fp32 for
    training, which is why logits taken inside the training process differ from a reload.
    The round-trip reference and every evaluation must come through this function.
    """
    peft = importlib.import_module("peft")
    model, tokenizer = load_model(name, quantize=quantize, dtype=dtype)
    model = peft.PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


@dataclass
class PolicyStats:
    calls: int = 0
    parse_failures: int = 0
    piped_actions: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    generate_seconds: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


class TransformersPolicy:
    """Qwen policy. `act` returns pre-action features from the generate call itself.

    Pre-action: last prompt token at `layers`, concatenated. Post-action: the mean of the
    same layers over the generated action tokens, from the same call (`last_post`).
    Construction loads the model unless `model` and `tokenizer` are passed in.
    """

    def __init__(
        self,
        model_name: str,
        *,
        model: Any = None,
        tokenizer: Any = None,
        layers: Sequence[int] | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        greedy: bool = False,
        quantize: bool = True,
        seed: int = 0,
        scene_in_prompt: bool = True,
    ) -> None:
        self.model_name = model_name
        # The hashed template shows task, skills and history only, so the starting room is
        # absent at step 0. `scene_in_prompt` appends the current scene after the rendered
        # template (see `build_prompt`). On by default.
        self.scene_in_prompt = scene_in_prompt
        if model is None or tokenizer is None:
            model, tokenizer = load_model(model_name, quantize=quantize)
        self.model = model
        self.tokenizer = tokenizer
        self._torch = importlib.import_module("torch")
        n_layers = int(self.model.config.num_hidden_layers)
        self.num_hidden_layers = n_layers
        self.hidden_size = int(self.model.config.hidden_size)
        self.layers = list(layers) if layers is not None else gut_layers(n_layers)
        if max(self.layers) > n_layers:
            raise ValueError(f"layers {self.layers} exceed depth {n_layers}")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.greedy = greedy
        self.seed = seed
        self.stats = PolicyStats()
        self.last_post: np.ndarray | None = None
        self.last_parse_ok = True
        self.last_text = ""
        self.last_parse_flags: list[bool] = []
        self.last_texts: list[str] = []
        self.last_piped_flags: list[bool] = []
        self._post_cache: dict[tuple[str, str], np.ndarray] = {}

    # -- helpers ---------------------------------------------------------------------------
    @property
    def feature_dim(self) -> int:
        return self.hidden_size * len(self.layers)

    def _device(self) -> Any:
        return next(self.model.parameters()).device

    def prompt_for(self, ctx: Context) -> str:
        return build_prompt(ctx, self.scene_in_prompt)

    def chat_text(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        text: str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return text

    def _encode(self, prompts: list[str]) -> Any:
        texts = [self.chat_text(prompt) for prompt in prompts]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True)
        return batch.to(self._device())

    def generate(
        self,
        prompts: list[str],
        *,
        greedy: bool | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        capture: bool = True,
    ) -> tuple[Any, Any]:
        torch = self._torch
        inputs = self._encode(prompts)
        use_greedy = self.greedy if greedy is None else greedy
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "return_dict_in_generate": True,
            "output_hidden_states": capture,
            "output_scores": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if use_greedy:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(do_sample=True, temperature=temperature or self.temperature)
        start = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        self.stats.generate_seconds += time.perf_counter() - start
        return inputs, out

    def _features(
        self, inputs: Any, out: Any, row: int, gen_ids: list[int], span: tuple[int, int] | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        torch = self._torch
        prompt_step = out.hidden_states[0]
        pre = torch.cat([prompt_step[layer][row, -1, :] for layer in self.layers], dim=-1)
        pre_np = pre.float().cpu().numpy()
        token_index = self._action_tokens(gen_ids, span)
        # hidden_states[t] (t >= 1) holds the state of generated token t-1. The final
        # generated token is never fed back, so it has no state in this call.
        usable = [index for index in token_index if index + 1 < len(out.hidden_states)]
        if not usable:
            return pre_np, None
        rows = []
        for index in usable:
            step = out.hidden_states[index + 1]
            rows.append(torch.cat([step[layer][row, -1, :] for layer in self.layers], dim=-1))
        post = torch.stack(rows).float().mean(dim=0).cpu().numpy()
        return pre_np, post

    def _action_tokens(self, gen_ids: list[int], span: tuple[int, int] | None) -> list[int]:
        if span is None:
            return []
        start, end = span
        picked: list[int] = []
        prev = 0
        for index in range(len(gen_ids)):
            text = self.tokenizer.decode(gen_ids[: index + 1], skip_special_tokens=True)
            cur = len(text)
            if cur > prev and prev < end and cur > start:
                picked.append(index)
            prev = cur
            if cur >= end:
                break
        return picked

    def _gen_ids(self, out: Any, prompt_len: int, row: int) -> list[int]:
        ids: list[int] = out.sequences[row, prompt_len:].tolist()
        stop = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        stop.update(getattr(self.model.generation_config, "eos_token_id", None) or [])
        trimmed: list[int] = []
        for token in ids:
            trimmed.append(token)
            if token in stop:
                break
        return trimmed

    def _logprobs(self, out: Any, row: int, gen_ids: list[int]) -> list[float]:
        torch = self._torch
        values: list[float] = []
        for step, token in enumerate(gen_ids):
            if step >= len(out.scores):
                break
            logp = torch.log_softmax(out.scores[step][row].float(), dim=-1)[token]
            values.append(float(logp))
        return values

    # -- Policy protocol ------------------------------------------------------------------
    def set_episode(self, seed: int) -> None:
        self.seed = seed
        self._torch.manual_seed(seed)
        self._post_cache.clear()

    def act_batch(
        self,
        ctxs: Sequence[Context],
        want_hidden: bool = True,
        greedy: bool | None = None,
        temperature: float | None = None,
    ) -> list[ActResult]:
        prompts = [self.prompt_for(ctx) for ctx in ctxs]
        inputs, out = self.generate(
            prompts, greedy=greedy, temperature=temperature, capture=want_hidden
        )
        prompt_len = int(inputs["input_ids"].shape[1])
        attention = inputs["attention_mask"]
        results: list[ActResult] = []
        posts: list[np.ndarray | None] = []
        flags: list[bool] = []
        texts: list[str] = []
        piped_flags: list[bool] = []
        for row, prompt in enumerate(prompts):
            gen_ids = self._gen_ids(out, prompt_len, row)
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            parsed = parse_reply(text)
            self.stats.calls += 1
            if not parsed.ok:
                self.stats.parse_failures += 1
            if parsed.piped:
                self.stats.piped_actions += 1
            texts.append(text)
            piped_flags.append(parsed.piped)
            hidden: np.ndarray | None = None
            post: np.ndarray | None = None
            if want_hidden:
                hidden, post = self._features(inputs, out, row, gen_ids, parsed.action_span)
                if post is not None:
                    self._post_cache[(prompt, parsed.action)] = post
            tokens_in = int(attention[row].sum())
            self.stats.tokens_in += tokens_in
            self.stats.tokens_out += len(gen_ids)
            posts.append(post)
            flags.append(parsed.ok)
            self.last_parse_ok = parsed.ok
            self.last_text = text
            results.append(
                ActResult(
                    thought=parsed.thought,
                    action=parsed.action,
                    hidden=hidden,
                    tokens_in=tokens_in,
                    tokens_out=len(gen_ids),
                    logprobs=self._logprobs(out, row, gen_ids),
                    parse_ok=parsed.ok,
                    raw=text,
                )
            )
        self.last_post = posts[-1] if posts else None
        self.last_parse_flags = flags
        self.last_texts = texts
        self.last_piped_flags = piped_flags
        return results

    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult:
        return self.act_batch([ctx], want_hidden=want_hidden)[0]

    def clear_step_cache(self) -> None:
        """Drop cached post-action vectors once a step is logged (bounds memory on long runs)."""
        self._post_cache.clear()

    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]:
        return self.act_batch([ctx] * n, greedy=False, temperature=temperature)

    def embed_action(self, ctx: Context, action: str) -> np.ndarray:
        """Post-action features for one candidate.

        For the action `act` just produced, this is the vector captured inside generate.
        Other candidates need a teacher-forced pass over `Action: <candidate>`.
        """
        prompt = self.prompt_for(ctx)
        cached = self._post_cache.get((prompt, action))
        if cached is not None:
            return cached
        torch = self._torch
        prefix = self.chat_text(prompt) + "Action: "
        full = prefix + action
        prefix_len = len(self.tokenizer(prefix)["input_ids"])
        ids = self.tokenizer(full, return_tensors="pt").to(self._device())
        with torch.no_grad():
            out = self.model(**ids, output_hidden_states=True)
        span = slice(prefix_len, int(ids["input_ids"].shape[1]))
        parts = [out.hidden_states[layer][0, span, :].float().mean(dim=0) for layer in self.layers]
        vector: np.ndarray = torch.cat(parts).cpu().numpy()
        return vector

    def reflect(self, ctx: Context, max_tokens: int) -> str:
        prompt = self.prompt_for(ctx) + REFLECT_INSTRUCTION + "\n"
        inputs, out = self.generate([prompt], greedy=True, max_new_tokens=max_tokens, capture=False)
        prompt_len = int(inputs["input_ids"].shape[1])
        text: str = self.tokenizer.decode(
            self._gen_ids(out, prompt_len, 0), skip_special_tokens=True
        )
        return text.strip()
