"""
CDT Adapter Step 1-2: Gate Traversal + Coverage Matrix.

Computes gate traversal and coverage matrix for ALL training events on the
base CDT. Run once; results are cached and reused by 02b_adapt_phases.py.

Output:
  {output_dir}/gate_traversal_gpt4mini.json
  {output_dir}/coverage_matrix.json

Usage:
  python src/adapter_tech/02a_compute_coverage.py \
    --base_cdt_pkl  openai_case/cdts/OpenAI_run1.cdt.v3.1.package.relation.pkl \
    --train_data    openai_case/new_data/all_train.json \
    --group "OpenAI" \
    --output_dir    openai_case/cdts/adapted
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

from adapter_utils import (
    load_cdt_pkl, cdt_to_dict, verbalize_tree,
    collect_node_statements, run_gate_traversal, build_node_events,
    check_coverage_for_node,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_cdt_pkl", required=True)
    parser.add_argument("--train_data", required=True,
                        help="Path to all_train.json (all training events)")
    parser.add_argument("--group", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gate_model", default="gpt-4.1-mini")
    parser.add_argument("--check_model", default="gpt-4.1-mini")
    parser.add_argument("--max_workers", type=int, default=16)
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

    # Load all training data
    all_train_data = json.loads(Path(args.train_data).read_text())
    all_events_by_id = {ev["event_id"]: ev for ev in all_train_data}

    # =================================================================
    # Step 1: Gate Traversal (once for all events)
    # =================================================================
    gate_cache_path = out / "gate_traversal_gpt4mini.json"

    print("[Step 1] Gate traversal (all events)...")
    all_traversal = run_gate_traversal(
        client, args.gate_model, base_dict, all_train_data,
        cache_path=str(gate_cache_path),
    )
    all_node_events = build_node_events(all_traversal)
    print(f"  {len(all_traversal)} events traversed")

    # =================================================================
    # Step 2: Coverage Check (once for all events on base CDT)
    # =================================================================
    node_stmts = collect_node_statements(base_dict)
    coverage_cache_path = out / "coverage_matrix.json"

    if coverage_cache_path.exists():
        print(f"\n[Step 2] Loading cached coverage matrix from {coverage_cache_path}")
        global_coverage = json.loads(coverage_cache_path.read_text())
    else:
        nodes_to_check = [
            nid for nid, stmts in node_stmts.items()
            if stmts and all_node_events.get(nid)
        ]
        print(f"\n[Step 2] Coverage check for {len(nodes_to_check)} nodes "
              f"(all {len(all_train_data)} events)...")

        global_coverage = {}
        for nid in tqdm(nodes_to_check, desc="Coverage"):
            stmts = node_stmts[nid]
            eids = all_node_events[nid]
            cov = check_coverage_for_node(
                client, args.check_model, stmts, eids, all_events_by_id,
                group=args.group, max_workers=args.max_workers,
            )
            global_coverage[nid] = cov

        coverage_cache_path.write_text(
            json.dumps(global_coverage, ensure_ascii=False, indent=2))
        print(f"  Saved coverage matrix to {coverage_cache_path}")

    # Print global coverage summary
    for nid, stmts in node_stmts.items():
        if not stmts or nid not in global_coverage:
            continue
        node_cov = global_coverage[nid]
        for s in stmts:
            stmt_cov = node_cov.get(s, {})
            n_yes = sum(1 for v in stmt_cov.values() if v == "yes")
            n_total = len(stmt_cov)
            if n_total > 0:
                tqdm.write(f"  {nid}: {n_yes}/{n_total} ({n_yes/n_total:.0%}) "
                           f"— {s[:60]}...")

    print("\nDone. Gate traversal and coverage matrix are cached.")


if __name__ == "__main__":
    main()
