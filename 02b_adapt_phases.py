"""
CDT Adapter Step 3-5: Per-Phase Adaptation.

Loads cached gate traversal + coverage matrix (from 02a_compute_coverage.py),
then for each phase: decide actions -> validate & generate -> apply.

Requires:
  {output_dir}/gate_traversal_gpt4mini.json
  {output_dir}/coverage_matrix.json

Output per phase:
  {output_dir}/phase_{N}.json           (adapted CDT)
  {output_dir}/phase_{N}_actions.json   (action log with provenance)
  {output_dir}/coverage_matrix_phase_{N}.json  (new-statement coverage cache)

Usage:
  python src/adapter_tech/02b_adapt_phases.py \
    --base_cdt_pkl  openai_case/cdts/OpenAI_run1.cdt.v3.1.package.relation.pkl \
    --data_dir      openai_case/new_data \
    --group "OpenAI" \
    --output_dir    openai_case/cdts/adapted \
    --phases phase_0 phase_1 phase_2 phase_3
"""

import argparse
import copy
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

from adapter_utils import (
    load_cdt_pkl, cdt_to_dict, verbalize_tree,
    collect_node_statements, build_node_events,
    get_node_path, format_node_path,
    check_coverage_for_node,
)


# ---------------------------------------------------------------------------
# Step 3: Rule-Based Decision
# ---------------------------------------------------------------------------

def decide_actions(
    node_stmts: Dict[str, List[str]],
    node_events: Dict[str, List[str]],
    coverage: Dict[str, Dict[str, Dict[str, str]]],
    keep_threshold: float = 0.65,
    delete_threshold: float = 0.2,
    min_uncovered: int = 3,
    min_node_events: int = 3,
) -> List[dict]:
    """Rule-based decisions per node.

    Order: delete first -> modify -> add.
    After deletes, recalculate covered_by_any excluding deleted statements.
    Add triggers when: uncovered events >= min_uncovered OR node has 0 statements after delete.

    Returns list of action dicts.
    """
    actions = []

    for nid, stmts in node_stmts.items():
        eids = node_events.get(nid, [])
        n_events = len(eids)
        if n_events <= min_node_events:
            for s in stmts:
                actions.append({"node_id": nid, "action": "keep",
                                "statement": s, "event_ids": list(eids),
                                "coverage_ratio": None,
                                "reason": f"only {n_events} events at this node (min={min_node_events})"})
            continue

        node_cov = coverage.get(nid, {})

        # --- Phase 1: Classify all statements ---
        stmt_info = []
        for s in stmts:
            stmt_cov = node_cov.get(s, {})
            n_yes = sum(1 for v in stmt_cov.values() if v == "yes")
            ratio = n_yes / n_events
            covered_eids = [eid for eid, v in stmt_cov.items() if v == "yes"]

            if ratio >= keep_threshold:
                act = "keep"
            elif ratio < delete_threshold:
                act = "delete"
            else:
                act = "modify"
            stmt_info.append((s, act, covered_eids, ratio))

        # --- Phase 2: Apply deletes, emit delete/keep/modify actions ---
        surviving_stmts = []
        for s, act, covered_eids, ratio in stmt_info:
            n_yes = len(covered_eids)
            actions.append({
                "node_id": nid, "action": act, "statement": s,
                "event_ids": covered_eids,
                "coverage_ratio": round(ratio, 3),
                "reason": f"coverage {n_yes}/{n_events} = {ratio:.1%}",
            })
            if act != "delete":
                surviving_stmts.append((s, covered_eids))

        # --- Phase 3: Recalculate covered_by_any excluding deleted ---
        covered_by_any = set()
        for s, covered_eids in surviving_stmts:
            covered_by_any.update(covered_eids)

        # --- Phase 4: Add logic ---
        uncovered = [eid for eid in eids if eid not in covered_by_any]
        n_surviving = len(surviving_stmts)

        if n_surviving == 0 and n_events > 0:
            actions.append({
                "node_id": nid, "action": "add",
                "statement": None,
                "event_ids": list(eids),
                "coverage_ratio": None,
                "reason": f"all {len(stmts)} statements deleted, "
                          f"add new for {n_events} events at this node",
            })
        elif len(uncovered) >= min_uncovered:
            actions.append({
                "node_id": nid, "action": "add",
                "statement": None,
                "event_ids": uncovered,
                "coverage_ratio": None,
                "reason": f"{len(uncovered)} events not covered by any surviving statement",
            })

    return actions


# ---------------------------------------------------------------------------
# Step 4: Re-Validate (generate + re-check)
# ---------------------------------------------------------------------------

NODE_PROMPT = """You are analyzing behavioral patterns of {group}.

## CDT path from Root to this node:
{path_text}

## Events reaching this node:
{events_section}

## Current statements at node [{node_id}] and their status:
{statements_section}

## Task
Based on the coverage analysis above, generate improved or new statements for this node.
- For each [MODIFY] statement: write an improved version that better captures the behavioral pattern across all events. Do NOT duplicate what [KEEP] statements already cover.
- For each [ADD] slot: write a new statement covering the uncovered events. Do NOT duplicate existing [KEEP] or [MODIFY] statements.
- Each statement should be one sentence, specific to the topic indicated by the gate path above.

Output in JSON format:
```json
{{
  "modify": {{
    "1": "improved statement for MODIFY #1",
    "2": "improved statement for MODIFY #2"
  }},
  "add": {{
    "1": "new statement for ADD #1"
  }}
}}
```
Only include keys for actions that exist above. If there are no MODIFY actions, use an empty object. Same for ADD."""


def format_events_brief(events: List[dict], max_n: int = 15) -> str:
    lines = []
    for ev in events[:max_n]:
        eid = ev.get("event_id", "?")
        bg = (ev.get("history") or "")[:200]
        act = (ev.get("action") or "")
        lines.append(f"[{eid}] Background: {bg}")
        lines.append(f"  Action: {act}")
    if len(events) > max_n:
        lines.append(f"... and {len(events) - max_n} more")
    return "\n".join(lines)


def _node_depth(nid: str) -> int:
    if nid == "Root":
        return 0
    return len(nid.split("-"))


def _apply_node_actions(cdt: dict, node_actions: List[dict],
                        target_id: str, node_id: str = "Root") -> dict:
    """Apply actions for a single node, keep everything else unchanged."""
    if node_id == target_id:
        new_stmts = []
        for a in node_actions:
            if a["action"] == "keep":
                new_stmts.append(a["statement"])
            elif a["action"] == "modify":
                new_stmts.append(a.get("new_statement", a["statement"]))
            elif a["action"] == "delete":
                pass
            elif a["action"] == "add" and a.get("new_statement"):
                new_stmts.append(a["new_statement"])
        if not node_actions:
            new_stmts = list(cdt.get("statements", []))
        result = {"statements": new_stmts,
                  "gates": list(cdt.get("gates", [])), "children": []}
        for i, child in enumerate(cdt.get("children", [])):
            result["children"].append(copy.deepcopy(child))
        return result

    result = {"statements": list(cdt.get("statements", [])),
              "gates": list(cdt.get("gates", [])), "children": []}
    for i, child in enumerate(cdt.get("children", [])):
        child_id = f"{node_id}-{i+1}" if node_id != "Root" else str(i + 1)
        result["children"].append(
            _apply_node_actions(child, node_actions, target_id, child_id))
    return result


def _build_node_prompt(
    group: str, nid: str, path_text: str,
    all_node_actions: List[dict],
    eids: List[str], events_by_id: Dict[str, dict],
) -> tuple:
    """Build a single NODE_PROMPT for all modify/add actions at a node."""
    stmt_lines = []
    modify_map = {}
    modify_counter = 0
    for act in all_node_actions:
        if act["action"] == "keep":
            ratio_str = f" (coverage {act['coverage_ratio']:.0%})" if act.get("coverage_ratio") is not None else ""
            stmt_lines.append(f"- [KEEP] \"{act['statement']}\"{ratio_str}")
        elif act["action"] == "delete":
            stmt_lines.append(f"- [DELETE] \"{act['statement']}\" ({act.get('reason', 'low grounding')})")
        elif act["action"] == "modify":
            modify_counter += 1
            key = str(modify_counter)
            covered_ids = act.get("event_ids", [])
            uncovered_ids = [eid for eid in eids if eid not in covered_ids]
            ratio_str = f" (coverage {act['coverage_ratio']:.0%})" if act.get("coverage_ratio") is not None else ""
            stmt_lines.append(f"- [MODIFY #{key}] \"{act['statement']}\"{ratio_str}")
            stmt_lines.append(f"  Covered events: {', '.join(covered_ids) if covered_ids else 'none'}")
            stmt_lines.append(f"  Uncovered events: {', '.join(uncovered_ids) if uncovered_ids else 'none'}")
            modify_map[key] = act

    add_map = {}
    add_counter = 0
    add_actions = [a for a in all_node_actions if a["action"] == "add"]
    for act in add_actions:
        add_counter += 1
        key = str(add_counter)
        uncov_ids = act.get("event_ids", [])
        stmt_lines.append(f"- [ADD #{key}] (new statement needed for uncovered events: {', '.join(uncov_ids)})")
        add_map[key] = act

    all_events = [events_by_id[eid] for eid in eids]
    events_text = format_events_brief(all_events, max_n=20)

    prompt = NODE_PROMPT.format(
        group=group, node_id=nid, path_text=path_text,
        statements_section="\n".join(stmt_lines),
        events_section=events_text,
    )
    return prompt, modify_map, add_map


def _parse_node_response(content: str) -> dict:
    try:
        match = re.findall(r"```json\n(.*?)\n```", content, re.DOTALL)
        if match:
            return json.loads(match[0].strip())
        return json.loads(content.strip())
    except Exception:
        return {}


def validate_and_generate(
    actions: List[dict],
    node_events: Dict[str, List[str]],
    events_by_id: Dict[str, dict],
    client: OpenAI,
    base_cdt: dict,
    gen_model: str = "gpt-4.1",
    check_model: str = "gpt-4.1-mini",
    group: str = "",
    add_coverage_threshold: float = 0.5,
    max_workers: int = 16,
    phase_id: str = "",
    output_dir: Optional[Path] = None,
) -> List[dict]:
    """Generate text for modify/add, then re-check coverage.

    Processes nodes level-by-level (root first), updating the working CDT
    after each node so child nodes see updated parent statements.
    New statement coverage is cached to coverage_matrix_{phase_id}.json.
    """
    cache_path = None
    if output_dir and phase_id:
        cache_path = output_dir / f"coverage_matrix_{phase_id}.json"

    cached_new_cov = {}
    if cache_path and cache_path.exists():
        cached_new_cov = json.loads(cache_path.read_text())
        print(f"  Loaded cached new-statement coverage from {cache_path}")

    gen_nodes = set()
    for a in actions:
        if a["action"] in ("modify", "add"):
            gen_nodes.add(a["node_id"])

    node_order = sorted(gen_nodes, key=_node_depth)

    node_to_actions = {}
    for a in actions:
        node_to_actions.setdefault(a["node_id"], []).append(a)

    working_cdt = copy.deepcopy(base_cdt)
    validated = []
    all_new_cov = {}

    for nid in tqdm(node_order, desc="Validate (level-order)"):
        eids = node_events.get(nid, [])
        path = get_node_path(working_cdt, nid)
        path_text = format_node_path(path)
        all_node_acts = node_to_actions.get(nid, [])

        prompt, modify_map, add_map = _build_node_prompt(
            group, nid, path_text, all_node_acts, eids, events_by_id,
        )

        resp = client.chat.completions.create(
            model=gen_model, temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        parsed = _parse_node_response(resp.choices[0].message.content)
        modify_results = parsed.get("modify", {})
        add_results = parsed.get("add", {})

        new_stmts = []
        stmt_origins = []
        for key, text in modify_results.items():
            if key in modify_map:
                text = text.strip().strip('"')
                new_stmts.append(text)
                stmt_origins.append(("modify", key))
        for key, text in add_results.items():
            if key in add_map:
                text = text.strip().strip('"')
                new_stmts.append(text)
                stmt_origins.append(("add", key))

        node_validated = []
        if new_stmts:
            stmts_to_check = [s for s in new_stmts
                              if s not in cached_new_cov.get(nid, {})]
            if stmts_to_check:
                fresh_cov = check_coverage_for_node(
                    client, check_model, stmts_to_check, eids, events_by_id,
                    group=group, max_workers=max_workers,
                )
            else:
                fresh_cov = {}

            node_new_cov = {}
            node_new_cov.update(cached_new_cov.get(nid, {}))
            node_new_cov.update(fresh_cov)
            all_new_cov.setdefault(nid, {}).update(node_new_cov)

            for new_text, (origin_type, key) in zip(new_stmts, stmt_origins):
                cov_data = node_new_cov.get(new_text, {})
                new_yes = [eid for eid, v in cov_data.items() if v == "yes"]
                n_relevant = len(cov_data)
                new_ratio = len(new_yes) / n_relevant if n_relevant > 0 else 0

                if origin_type == "modify":
                    act = modify_map[key]
                    old_ratio = act["coverage_ratio"]
                    if round(new_ratio, 3) > round(old_ratio, 3):
                        result = {
                            **act, "action": "modify",
                            "new_statement": new_text,
                            "new_event_ids": new_yes,
                            "new_coverage_ratio": round(new_ratio, 3),
                            "reason": f"coverage improved {old_ratio:.1%} -> {new_ratio:.1%}",
                        }
                        node_validated.append(result)
                        tqdm.write(f"  {nid} MODIFY ok {old_ratio:.0%}->{new_ratio:.0%} "
                                   f"{new_text[:60]}...")
                    else:
                        result = {
                            **act, "action": "keep",
                            "reason": f"modify rejected: {old_ratio:.1%}->{new_ratio:.1%} (no improvement)",
                            "rejected_new": new_text,
                        }
                        node_validated.append(result)
                        tqdm.write(f"  {nid} MODIFY x {old_ratio:.0%}->{new_ratio:.0%} -> keep")

                elif origin_type == "add":
                    act = add_map[key]
                    target_eids = act["event_ids"]
                    target_covered = [eid for eid in target_eids if cov_data.get(eid) == "yes"]
                    target_ratio = len(target_covered) / len(target_eids) if target_eids else 0

                    if target_ratio >= add_coverage_threshold:
                        result = {
                            **act, "action": "add",
                            "new_statement": new_text,
                            "new_event_ids": new_yes,
                            "target_coverage": round(target_ratio, 3),
                            "reason": f"covers {len(target_covered)}/{len(target_eids)} "
                                      f"uncovered events ({target_ratio:.0%})",
                        }
                        node_validated.append(result)
                        tqdm.write(f"  {nid} ADD ok {target_ratio:.0%} of uncovered, "
                                   f"total {len(new_yes)}/{len(eids)} -- "
                                   f"{new_text[:60]}...")
                    else:
                        tqdm.write(f"  {nid} ADD x only {target_ratio:.0%} of "
                                   f"uncovered events -- {new_text[:60]}...")

        for key, act in modify_map.items():
            if not any(r.get("statement") == act["statement"] for r in node_validated):
                result = {**act, "action": "keep",
                          "reason": "model did not return replacement"}
                node_validated.append(result)
                tqdm.write(f"  {nid} MODIFY x (no output) -> keep")

        for act in all_node_acts:
            if act["action"] in ("keep", "delete"):
                validated.append(act)
        validated.extend(node_validated)

        all_final = [a for a in validated if a["node_id"] == nid]
        working_cdt = _apply_node_actions(working_cdt, all_final, nid)

    if cache_path and all_new_cov:
        cache_path.write_text(
            json.dumps(all_new_cov, ensure_ascii=False, indent=2))
        print(f"  Saved new-statement coverage to {cache_path}")

    for nid, acts in node_to_actions.items():
        if nid not in gen_nodes:
            validated.extend(acts)

    return validated


# ---------------------------------------------------------------------------
# Step 5: Apply actions + output
# ---------------------------------------------------------------------------

def apply_actions_to_cdt(cdt: dict, actions: List[dict],
                         node_id: str = "Root") -> dict:
    """Apply validated actions to produce adapted CDT."""
    node_actions = [a for a in actions if a["node_id"] == node_id]

    new_stmts = []
    for a in node_actions:
        if a["action"] == "keep":
            new_stmts.append(a["statement"])
        elif a["action"] == "modify":
            new_stmts.append(a.get("new_statement", a["statement"]))
        elif a["action"] == "delete":
            pass
        elif a["action"] == "add" and a.get("new_statement"):
            new_stmts.append(a["new_statement"])

    if not node_actions:
        new_stmts = list(cdt.get("statements", []))

    result = {
        "statements": new_stmts,
        "gates": list(cdt.get("gates", [])),
        "children": [],
    }

    for i, child in enumerate(cdt.get("children", [])):
        child_id = f"{node_id}-{i+1}" if node_id != "Root" else str(i + 1)
        result["children"].append(
            apply_actions_to_cdt(child, actions, child_id))

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_cdt_pkl", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gen_model", default="gpt-4.1")
    parser.add_argument("--check_model", default="gpt-4.1-mini")
    parser.add_argument("--keep_threshold", type=float, default=0.65)
    parser.add_argument("--delete_threshold", type=float, default=0.2)
    parser.add_argument("--min_uncovered", type=int, default=3)
    parser.add_argument("--min_node_events", type=int, default=3)
    parser.add_argument("--add_coverage_threshold", type=float, default=0.65)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--phases", nargs="*", default=None)
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
    client = OpenAI()

    # Load base CDT
    pkg = load_cdt_pkl(args.base_cdt_pkl)
    topic_key = list(pkg["topic2cdt"].keys())[0]
    base_dict = cdt_to_dict(pkg["topic2cdt"][topic_key])

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Base CDT: {topic_key}")
    print(verbalize_tree(base_dict))
    print()

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())

    # Load cached gate traversal and coverage matrix
    gate_cache_path = out / "gate_traversal_gpt4mini.json"
    coverage_cache_path = out / "coverage_matrix.json"

    if not gate_cache_path.exists():
        print(f"ERROR: {gate_cache_path} not found. Run 02a_compute_coverage.py first.")
        return
    if not coverage_cache_path.exists():
        print(f"ERROR: {coverage_cache_path} not found. Run 02a_compute_coverage.py first.")
        return

    all_traversal = json.loads(gate_cache_path.read_text())
    all_traversal_by_id = {r["event_id"]: r for r in all_traversal}
    global_coverage = json.loads(coverage_cache_path.read_text())
    node_stmts = collect_node_statements(base_dict)

    print(f"Loaded gate traversal ({len(all_traversal)} events) and coverage matrix.")

    for phase_id, phase_info in meta.items():
        if args.phases and phase_id not in args.phases:
            continue
        train_path = data_dir / phase_id / "train.json"
        if not train_path.exists() or phase_info.get("train", 0) == 0:
            continue

        train_data = json.loads(train_path.read_text())
        events_by_id = {ev["event_id"]: ev for ev in train_data}
        phase_name = phase_info.get("phase_name", phase_id)
        date_range = phase_info.get("date_range", "")

        print(f"\n{'='*60}")
        print(f"{phase_id}: {phase_name}  ({date_range})")
        print(f"{len(train_data)} training events")
        print(f"{'='*60}")

        # Filter gate traversal for this phase's events
        phase_eids = set(events_by_id.keys())
        traversal = [all_traversal_by_id[eid] for eid in phase_eids
                     if eid in all_traversal_by_id]
        node_events = build_node_events(traversal)

        # Print node-event summary
        for nid in sorted(node_events.keys(),
                          key=lambda x: ([0] if x == "Root" else
                                         [int(p) for p in x.split("-")])):
            print(f"  {nid}: {len(node_events[nid])} events")

        # Filter global coverage to this phase's events
        all_coverage = {}
        for nid, stmts in node_stmts.items():
            eids = node_events.get(nid, [])
            if not stmts or not eids:
                continue
            phase_eids_set = set(eids)
            node_cov = global_coverage.get(nid, {})
            all_coverage[nid] = {
                s: {eid: v for eid, v in node_cov.get(s, {}).items()
                    if eid in phase_eids_set}
                for s in stmts
            }

            for s in stmts:
                stmt_cov = all_coverage[nid].get(s, {})
                n_cov = sum(1 for v in stmt_cov.values() if v == "yes")
                ratio = n_cov / len(eids) if eids else 0
                print(f"  {nid}: {ratio:.0%} ({n_cov}/{len(eids)}) "
                      f"— {s[:60]}...")

        # =================================================================
        # Step 3: Rule-Based Decision
        # =================================================================
        print(f"\n[Step 3] Rule-based decisions...")
        actions = decide_actions(
            node_stmts, node_events, all_coverage,
            keep_threshold=args.keep_threshold,
            delete_threshold=args.delete_threshold,
            min_uncovered=args.min_uncovered,
            min_node_events=args.min_node_events,
        )

        action_counts = Counter(a["action"] for a in actions)
        print(f"  Decisions: {dict(action_counts)}")
        for a in actions:
            if a["action"] != "keep":
                stmt_preview = (a.get("statement") or "(new)")[:50]
                print(f"  {a['node_id']} {a['action'].upper()}: "
                      f"{a['reason']} — {stmt_preview}")

        # =================================================================
        # Step 4: Re-Validate
        # =================================================================
        n_to_validate = sum(1 for a in actions
                            if a["action"] in ("modify", "add"))
        if n_to_validate > 0:
            print(f"\n[Step 4] Validating {n_to_validate} modify/add actions...")
            actions = validate_and_generate(
                actions, node_events, events_by_id, client,
                base_cdt=base_dict,
                gen_model=args.gen_model,
                check_model=args.check_model,
                group=args.group,
                add_coverage_threshold=args.add_coverage_threshold,
                max_workers=args.max_workers,
                phase_id=phase_id,
                output_dir=out,
            )
        else:
            print("\n[Step 4] Nothing to validate.")

        # =================================================================
        # Step 5: Apply + Output
        # =================================================================
        print(f"\n[Step 5] Applying actions...")
        adapted_cdt = apply_actions_to_cdt(
            copy.deepcopy(base_dict), actions)

        final_counts = Counter(a["action"] for a in actions)
        n_orig = sum(len(s) for s in node_stmts.values())
        n_final = n_orig - final_counts.get("delete", 0) + final_counts.get("add", 0)
        print(f"  Final: {dict(final_counts)}")
        print(f"  Statements: {n_orig} -> {n_final}")

        (out / f"{phase_id}.json").write_text(
            json.dumps(adapted_cdt, ensure_ascii=False, indent=2))

        action_log = {
            "phase_id": phase_id,
            "phase_name": phase_name,
            "date_range": date_range,
            "thresholds": {
                "keep": args.keep_threshold,
                "delete": args.delete_threshold,
                "min_uncovered": args.min_uncovered,
                "add_coverage": args.add_coverage_threshold,
            },
            "node_event_counts": {nid: len(eids)
                                  for nid, eids in node_events.items()},
            "actions": actions,
        }
        (out / f"{phase_id}_actions.json").write_text(
            json.dumps(action_log, ensure_ascii=False, indent=2))

        print(f"\n  Saved {phase_id}.json")
        print(f"  Saved {phase_id}_actions.json")

    print("\nDone.")


if __name__ == "__main__":
    main()
