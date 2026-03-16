"""Shared utilities for CDT adapter pipeline."""

import copy
import json
import pickle
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm
from openai import OpenAI


# ---------------------------------------------------------------------------
# CDT helpers
# ---------------------------------------------------------------------------

class CDT_Node:
    def __init__(self):
        self.statements: List[str] = []
        self.gates: List[str] = []
        self.children: List["CDT_Node"] = []


def load_cdt_pkl(path: str) -> Dict[str, Any]:
    class RenameUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "CDT_Node":
                return CDT_Node
            return super().find_class(module, name)
    with open(path, "rb") as f:
        return RenameUnpickler(f).load()


def cdt_to_dict(node: CDT_Node) -> dict:
    d = {"statements": list(node.statements), "gates": [], "children": []}
    for gate, child in zip(node.gates, node.children):
        d["gates"].append(gate)
        d["children"].append(cdt_to_dict(child))
    return d


def verbalize_tree(d: dict, node_id: str = "Root", indent: int = 0) -> str:
    pad = "  " * indent
    lines = [f"{pad}[{node_id}] Statements ({len(d.get('statements', []))}):"]
    for s in d.get("statements", []):
        lines.append(f"{pad}  - {s}")
    if not d.get("statements"):
        lines.append(f"{pad}  (none)")
    for i, (gate, child) in enumerate(zip(d.get("gates", []), d.get("children", []))):
        gid = f"{node_id}-{i+1}" if node_id != "Root" else str(i + 1)
        lines.append(f'{pad}  Gate [{gid}]: "{gate[:80]}"')
        lines.append(verbalize_tree(child, gid, indent + 2))
    return "\n".join(lines)


def get_node_path(cdt: dict, target_id: str, node_id: str = "Root") -> List[dict]:
    """Return path from Root to target node as list of {node_id, gate, statements}."""
    if node_id == target_id:
        return [{"node_id": node_id, "gate": None,
                 "statements": list(cdt.get("statements", []))}]
    for i, (gate, child) in enumerate(zip(cdt.get("gates", []),
                                          cdt.get("children", []))):
        child_id = f"{node_id}-{i+1}" if node_id != "Root" else str(i + 1)
        sub = get_node_path(child, target_id, child_id)
        if sub:
            return [{"node_id": node_id, "gate": gate,
                     "statements": list(cdt.get("statements", []))}] + sub
    return []


def format_node_path(path: List[dict]) -> str:
    """Format path for inclusion in prompts."""
    lines = []
    for step in path:
        nid = step["node_id"]
        if step["gate"]:
            lines.append(f"  -> Gate: \"{step['gate']}\"")
        lines.append(f"  [{nid}] Statements:")
        for s in step["statements"]:
            lines.append(f"    - {s}")
        if not step["statements"]:
            lines.append(f"    (none)")
    return "\n".join(lines)


def collect_node_statements(cdt: dict, node_id: str = "Root") -> Dict[str, List[str]]:
    """Build mapping: node_id -> [statements]."""
    result = {node_id: list(cdt.get("statements", []))}
    for i, child in enumerate(cdt.get("children", [])):
        child_id = f"{node_id}-{i+1}" if node_id != "Root" else str(i + 1)
        result.update(collect_node_statements(child, child_id))
    return result


# ---------------------------------------------------------------------------
# Gate Traversal
# ---------------------------------------------------------------------------

def check_gate_gpt(client: OpenAI, model: str, scene: str, gate: str) -> bool:
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=5,
        messages=[{"role": "user", "content":
                   f"Scene: {scene}\n\nQuestion: {gate}\n\nDirectly answer only yes/no/unknown."}],
    )
    return resp.choices[0].message.content.strip().lower().startswith("yes")


def traverse_gates(client: OpenAI, model: str, cdt: dict, scene: str,
                   prefix: str = "") -> List[str]:
    """Walk CDT gates for one scene, return list of activated gate IDs."""
    activated = []
    for i, (gate, child) in enumerate(zip(cdt.get("gates", []),
                                          cdt.get("children", []))):
        gid = f"{prefix}-{i+1}" if prefix else str(i + 1)
        if check_gate_gpt(client, model, scene, gate):
            activated.append(gid)
            activated.extend(traverse_gates(client, model, child, scene, gid))
    return activated


def run_gate_traversal(client: OpenAI, model: str, cdt: dict,
                       events: List[dict], cache_path: Optional[str] = None,
                       ) -> List[dict]:
    """Run gate traversal for all events. Returns list of {event_id, gates}."""
    if cache_path and Path(cache_path).exists():
        print(f"  Loading cached gate traversal from {cache_path}")
        return json.loads(Path(cache_path).read_text())

    results = []
    for ev in tqdm(events, desc="Gate traversal"):
        bg = (ev.get("history") or "").strip()
        gates = traverse_gates(client, model, cdt, bg)
        results.append({"event_id": ev["event_id"], "gates": gates})

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def build_node_events(traversal: List[dict]) -> Dict[str, List[str]]:
    """Convert per-event gate lists -> per-node event lists."""
    node_events = defaultdict(list)
    for r in traversal:
        eid = r["event_id"]
        node_events["Root"].append(eid)
        for gid in r["gates"]:
            node_events[gid].append(eid)
    return dict(node_events)


# ---------------------------------------------------------------------------
# Coverage Check
# ---------------------------------------------------------------------------

COVERAGE_PROMPT = """Group: {group}

Action: {action}

Statement: {statement}

Question: Is the action consistent with the behavioral pattern described in the statement?

yes: the action follows or reflects the pattern described in the statement.

no: the action is unrelated to or contradicts the pattern described in the statement.

Directly answer only yes/no."""


def check_coverage_single(client: OpenAI, model: str,
                          group: str, action: str,
                          statement: str) -> str:
    """Returns 'yes' or 'no'."""
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=5,
        messages=[{"role": "user", "content": COVERAGE_PROMPT.format(
            group=group, action=action, statement=statement)}],
    )
    answer = resp.choices[0].message.content.strip().lower()
    if answer.startswith("yes"):
        return "yes"
    return "no"


def check_coverage_for_node(
    client: OpenAI, model: str,
    statements: List[str],
    event_ids: List[str],
    events_by_id: Dict[str, dict],
    group: str = "",
    max_workers: int = 16,
) -> Dict[str, Dict[str, str]]:
    """Check coverage for all (statement, event) pairs at a node.

    Returns {statement_text: {event_id: 'yes'/'no'/'unknown'}}.
    """
    if not statements or not event_ids:
        return {}

    matrix = {s: {} for s in statements}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_key = {}
        for stmt in statements:
            for eid in event_ids:
                ev = events_by_id[eid]
                act = (ev.get("action") or "").strip()
                fut = pool.submit(check_coverage_single, client, model,
                                  group, act, stmt)
                future_to_key[fut] = (stmt, eid)

        for fut in as_completed(future_to_key):
            stmt, eid = future_to_key[fut]
            matrix[stmt][eid] = fut.result()

    return matrix
