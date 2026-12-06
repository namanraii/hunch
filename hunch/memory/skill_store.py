"""SQLite skill library with a hard size cap and a hard injection budget."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hunch.memory.retrieval import mmr_indices
from hunch.textutil import cosine, hash_embed, sha256_text, token_count

EMBED_DIM = 64


@dataclass
class Skill:
    id: str
    name: str
    task_type: str
    trigger_text: str
    preconditions: str
    steps: list[str]
    pitfalls: list[str]
    evidence_episode_ids: list[str]
    created_cycle: int
    last_used_cycle: int
    uses: int
    successes_when_used: int
    utility_ema: float
    status: str
    ab_with_success: float | None = None
    ab_without_success: float | None = None
    ab_with_noop: float | None = None
    ab_without_noop: float | None = None

    def injection_text(self) -> str:
        steps = ", ".join(self.steps)
        watch = "; ".join(self.pitfalls) if self.pitfalls else "none"
        return f"{self.name}: {steps}. Watch out: {watch}"

    def embed_source(self) -> str:
        return " ".join([self.name, self.task_type, self.trigger_text, *self.steps, *self.pitfalls])


def skill_id_for(task_type: str, steps: list[str]) -> str:
    return "sk_" + sha256_text(task_type + "|" + "|".join(steps))[:12]


class SkillStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS skills (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                trigger_text TEXT NOT NULL,
                preconditions TEXT NOT NULL,
                steps TEXT NOT NULL,
                pitfalls TEXT NOT NULL,
                evidence_episode_ids TEXT NOT NULL,
                created_cycle INTEGER NOT NULL,
                last_used_cycle INTEGER NOT NULL,
                uses INTEGER NOT NULL,
                successes_when_used INTEGER NOT NULL,
                utility_ema REAL NOT NULL,
                embedding BLOB NOT NULL,
                status TEXT NOT NULL,
                ab_with_success REAL,
                ab_without_success REAL,
                ab_with_noop REAL,
                ab_without_noop REAL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.commit()
            self._conn.close()
        except sqlite3.ProgrammingError:
            return

    def add(self, skill: Skill, merge_cosine: float = 0.88) -> str:
        vector = hash_embed(skill.embed_source(), EMBED_DIM)
        for existing, other in self._vectors(skill.task_type):
            if cosine(vector, other) >= merge_cosine:
                evidence = list(
                    dict.fromkeys([*existing.evidence_episode_ids, *skill.evidence_episode_ids])
                )
                self._conn.execute(
                    "UPDATE skills SET evidence_episode_ids = ? WHERE id = ?",
                    (json.dumps(evidence), existing.id),
                )
                self._conn.commit()
                return existing.id
        self._conn.execute(
            """
            INSERT INTO skills (
                id, name, task_type, trigger_text, preconditions, steps, pitfalls,
                evidence_episode_ids, created_cycle, last_used_cycle, uses,
                successes_when_used, utility_ema, embedding, status,
                ab_with_success, ab_without_success, ab_with_noop, ab_without_noop
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                skill.id,
                skill.name,
                skill.task_type,
                skill.trigger_text,
                skill.preconditions,
                json.dumps(skill.steps),
                json.dumps(skill.pitfalls),
                json.dumps(skill.evidence_episode_ids),
                skill.created_cycle,
                skill.last_used_cycle,
                skill.uses,
                skill.successes_when_used,
                skill.utility_ema,
                vector.tobytes(),
                skill.status,
                skill.ab_with_success,
                skill.ab_without_success,
                skill.ab_with_noop,
                skill.ab_without_noop,
            ),
        )
        self._conn.commit()
        return skill.id

    def retrieve(
        self,
        query: str,
        k: int,
        task_type: str | None,
        token_cap: int,
        avoid: list[str] | None = None,
    ) -> list[Skill]:
        rows = self.list_skills(statuses=("active", "candidate"))
        if task_type is not None:
            typed = [skill for skill in rows if skill.task_type == task_type]
            if typed:
                rows = typed
        if avoid:
            blocked = set(avoid)
            kept = [skill for skill in rows if not any(step in blocked for step in skill.steps)]
            rows = kept or rows
        if not rows:
            return []
        query_vec = hash_embed(query, EMBED_DIM)
        vectors = [self._embedding(skill.id) for skill in rows]
        order = mmr_indices(query_vec, vectors, k)
        chosen: list[Skill] = []
        used = 0
        for index in order:
            text = rows[index].injection_text()
            cost = token_count(text)
            if chosen and used + cost > token_cap:
                continue
            if not chosen and cost > token_cap:
                continue
            chosen.append(rows[index])
            used += cost
        return chosen

    def record_use(self, skill_id: str, success: bool, cycle: int) -> None:
        row = self._conn.execute("SELECT * FROM skills WHERE id = ?", (skill_id,)).fetchone()
        if row is None:
            return
        uses = int(row["uses"]) + 1
        successes = int(row["successes_when_used"]) + (1 if success else 0)
        utility = 0.9 * float(row["utility_ema"]) + 0.1 * (1.0 if success else 0.0)
        self._conn.execute(
            """
            UPDATE skills
            SET uses = ?, successes_when_used = ?, utility_ema = ?, last_used_cycle = ?
            WHERE id = ?
            """,
            (uses, successes, utility, cycle, skill_id),
        )
        self._conn.commit()

    def decay_and_cap(self, cycle: int, decay: float, min_uses: int, cap: int) -> list[str]:
        pruned: list[str] = []
        rows = self._conn.execute(
            "SELECT id, uses, utility_ema, last_used_cycle, status FROM skills"
        ).fetchall()
        for row in rows:
            if row["status"] == "pruned":
                continue
            if int(row["last_used_cycle"]) < cycle:
                updated = float(row["utility_ema"]) * decay
                self._conn.execute(
                    "UPDATE skills SET utility_ema = ? WHERE id = ?",
                    (updated, row["id"]),
                )
                if int(row["uses"]) >= min_uses and updated < 0.2:
                    self._conn.execute(
                        "UPDATE skills SET status = 'pruned' WHERE id = ?",
                        (row["id"],),
                    )
                    pruned.append(str(row["id"]))
        self._conn.commit()
        while self.count_open() > cap:
            victim = self._lowest(min_uses=min_uses)
            if victim is None:
                victim = self._lowest(min_uses=0)
            if victim is None:
                break
            self._conn.execute("UPDATE skills SET status = 'pruned' WHERE id = ?", (victim,))
            self._conn.commit()
            pruned.append(victim)
        return pruned

    def promote_candidates(self) -> None:
        self._conn.execute("UPDATE skills SET status = 'active' WHERE status = 'candidate'")
        self._conn.commit()

    def list_skills(self, statuses: tuple[str, ...] | None = None) -> list[Skill]:
        if statuses is None:
            rows = self._conn.execute("SELECT * FROM skills ORDER BY id").fetchall()
        else:
            marks = ",".join("?" for _ in statuses)
            rows = self._conn.execute(
                f"SELECT * FROM skills WHERE status IN ({marks}) ORDER BY id",
                statuses,
            ).fetchall()
        return [self._row_to_skill(row) for row in rows]

    def count_open(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM skills WHERE status IN ('active', 'candidate')"
        ).fetchone()
        return int(row["n"]) if row is not None else 0

    def export_markdown(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for skill in self.list_skills():
            evidence = ", ".join(skill.evidence_episode_ids) or "(none)"
            steps = "\n".join(f"- {step}" for step in skill.steps) or "- (none)"
            pitfalls = "\n".join(f"- {note}" for note in skill.pitfalls) or "- (none)"
            body = (
                f"# {skill.name}\n\n"
                f"Status: {skill.status}\n\n"
                f"Task type: {skill.task_type}\n\n"
                f"When to use: {skill.trigger_text}\n\n"
                f"## Steps\n\n{steps}\n\n"
                f"## Pitfalls\n\n{pitfalls}\n\n"
                f"## Evidence\n\n{evidence}\n"
            )
            (directory / f"{skill.id}.md").write_text(body)

    def _vectors(self, task_type: str) -> list[tuple[Skill, np.ndarray]]:
        rows = [
            skill
            for skill in self.list_skills(statuses=("active", "candidate"))
            if skill.task_type == task_type
        ]
        return [(skill, self._embedding(skill.id)) for skill in rows]

    def _embedding(self, skill_id: str) -> np.ndarray:
        row = self._conn.execute(
            "SELECT embedding FROM skills WHERE id = ?", (skill_id,)
        ).fetchone()
        if row is None:
            return np.zeros(EMBED_DIM, dtype=np.float32)
        return np.frombuffer(row["embedding"], dtype=np.float32).copy()

    def _lowest(self, min_uses: int) -> str | None:
        row = self._conn.execute(
            """
            SELECT id FROM skills
            WHERE status IN ('active', 'candidate') AND uses >= ?
            ORDER BY utility_ema ASC, id ASC
            LIMIT 1
            """,
            (min_uses,),
        ).fetchone()
        return None if row is None else str(row["id"])

    def _row_to_skill(self, row: sqlite3.Row) -> Skill:
        return Skill(
            id=str(row["id"]),
            name=str(row["name"]),
            task_type=str(row["task_type"]),
            trigger_text=str(row["trigger_text"]),
            preconditions=str(row["preconditions"]),
            steps=list(json.loads(str(row["steps"]))),
            pitfalls=list(json.loads(str(row["pitfalls"]))),
            evidence_episode_ids=list(json.loads(str(row["evidence_episode_ids"]))),
            created_cycle=int(row["created_cycle"]),
            last_used_cycle=int(row["last_used_cycle"]),
            uses=int(row["uses"]),
            successes_when_used=int(row["successes_when_used"]),
            utility_ema=float(row["utility_ema"]),
            status=str(row["status"]),
            ab_with_success=row["ab_with_success"],
            ab_without_success=row["ab_without_success"],
            ab_with_noop=row["ab_with_noop"],
            ab_without_noop=row["ab_without_noop"],
        )
