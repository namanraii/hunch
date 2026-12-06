"""A single HTML file so a night can be inspected without Streamlit."""

from __future__ import annotations

import html
import json
from pathlib import Path

from hunch.storage import read_jsonl


def write_dashboard(run_dir: Path) -> Path:
    episodes: list[dict[str, object]] = []
    for steps_path in sorted(run_dir.glob("cycle_*/wake/steps.jsonl")):
        cycle = steps_path.parents[1].name
        for row in read_jsonl(steps_path):
            episodes.append(
                {
                    "cycle": cycle,
                    "episode_id": row["episode_id"],
                    "t": row["t"],
                    "action": row["action"],
                    "p_fail": row["p_fail"],
                    "p_noop": row["p_noop"],
                    "p_loop": row["p_loop"],
                    "intervention_level": row["intervention_level"],
                    "observation": row["observation"],
                }
            )
    payload = json.dumps(episodes).replace("<", "\\u003c")
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>HUNCH run</title>
<style>
body {{ font: 15px/1.4 sans-serif; margin: 2rem; background: #f6f4ef; color: #1c1b19; }}
.bar {{ height: 8px; background: #c4552a; margin: 2px 0 8px; }}
.step {{ border-bottom: 1px solid #ddd; padding: 8px 0; }}
.flag {{ color: #8a3b16; font-weight: 600; }}
</style>
</head>
<body>
<h1>HUNCH</h1>
<p>{html.escape(run_dir.name)} · {len(episodes)} logged steps · gut scores are p_fail.</p>
<div id="steps"></div>
<script id="data" type="application/json">{payload}</script>
<script>
const rows = JSON.parse(document.getElementById("data").textContent);
const root = document.getElementById("steps");
for (const row of rows.slice(0, 80)) {{
  const block = document.createElement("div");
  block.className = "step";
  const width = Math.round(Math.max(0, Math.min(1, row.p_fail)) * 100);
  const flag = row.intervention_level > 0 ? " · intervention L" + row.intervention_level : "";
  block.innerHTML = "<div>" + row.episode_id + " t" + row.t + " · " + row.action + flag + "</div>"
    + "<div class=\\"bar\\" style=\\"width:" + width + "%\\"></div>";
  root.appendChild(block);
}}
</script>
</body>
</html>
"""
    path = run_dir / "dashboard.html"
    path.write_text(document)
    return path
