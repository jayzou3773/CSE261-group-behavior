"""
Run Qwen inference with DeBERTa-based CDT tree traversal.

This mirrors the traversal logic in src/inference/run_qwen_with_cdt.py:
  1. Walk the CDT tree from root.
  2. At each node collect its statements.
  3. For each gate, use a DeBERTa classifier to check yes/no against the scene.
  4. If YES, recurse into the child sub-tree.
  5. All collected statements become "# Background Knowledge" in the prompt.

Modes:
  base         – scene + question only
  base_cdt     – traverse original base CDT tree + scene + question
  adapted_cdt  – traverse adapted CDT tree  + scene + question

Usage:
  python src/adapter/03_run_inference_tree.py \
    --adapter_dir data/Apple/adapter_phase \
    --adapted_cdt_dir data/Apple/adapter_phase/adapted_cdts \
    --cdt_pkl "packages/Apple.cdt.v3.1.package.relation.pkl" \
    --group "Apple Inc." --group_id Apple \
    --output_dir outputs/adapter_phase \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --discriminator_path KomeijiForce/deberta-v3-base-rp-nli
"""

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Prompts  (same format as run_qwen_with_cdt.py)
# ---------------------------------------------------------------------------

PROMPT_BASE = """# Scene
{scene}

# Question
{question} Answer a concise narration in one sentence."""

PROMPT_BG = """# Background Knowledge
{background}

# Scene
{scene}

# Question
{question} Answer a concise narration in one sentence."""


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


def traverse_node(node: CDT_Node, scene: str, check_fn) -> List[str]:
    """Traverse CDT_Node tree (for base CDT loaded from pickle)."""
    stmts = list(node.statements)
    for gate, child in zip(node.gates, node.children):
        if check_fn([scene], [gate])[0]:
            stmts.extend(traverse_node(child, scene, check_fn))
    return stmts


def traverse_dict(d: dict, scene: str, check_fn) -> List[str]:
    """Traverse CDT dict tree (for adapted CDTs loaded from JSON)."""
    stmts = list(d.get("statements", []))
    for gate, child in zip(d.get("gates", []), d.get("children", [])):
        if check_fn([scene], [gate])[0]:
            stmts.extend(traverse_dict(child, scene, check_fn))
    return stmts


def collect_base_grounding(
    scene: str,
    last_chars: List[str],
    group: str,
    cdt_pkg: Dict[str, Any],
    check_fn,
) -> str:
    """Collect grounding from full CDT package (same as run_qwen_with_cdt.py)."""
    parts: List[str] = []
    for topic, tree in cdt_pkg["topic2cdt"].items():
        parts.append(f"# {topic}")
        parts.extend(traverse_node(tree, scene, check_fn))
    for c in last_chars:
        rel_topic = f"{group}'s interaction with {c}"
        rel_tree = cdt_pkg.get("rel_topic2cdt", {}).get(rel_topic)
        if rel_tree is not None:
            parts.append(f"# {rel_topic}")
            parts.extend(traverse_node(rel_tree, scene, check_fn))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def load_lm(model_name: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", torch_dtype="auto", trust_remote_code=True
    )
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
        model.config.pad_token_id = tok.eos_token_id
    return model, tok


def load_gate_classifier(disc_path: str, device_id: int = 0):
    tok = AutoTokenizer.from_pretrained(disc_path)
    clf = AutoModelForSequenceClassification.from_pretrained(disc_path)
    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    clf = clf.to(dev)

    def check_fn(texts: List[str], questions: List[str]) -> List[Optional[bool]]:
        prompts = [
            f"Scene: {t}\n\nQuestion: {q}\n\nDirectly answer only yes/no/unknown."
            for t, q in zip(texts, questions)
        ]
        with torch.no_grad():
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True).to(dev)
            logits = clf(**enc).logits
            choices = logits.argmax(-1)
        # class 0→False(no), 1→None(unknown), 2→True(yes)
        return [[False, None, True][c.item()] for c in choices]

    return check_fn


def load_gate_classifier_openai(model_name: str = "gpt-4o-mini"):
    """OpenAI-based gate classifier matching the generate_and_select_cdt.py style."""
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
    oai_client = OpenAI()

    def check_fn(texts: List[str], questions: List[str]) -> List[Optional[bool]]:
        items = [{"scene": t, "question": q} for t, q in zip(texts, questions)]
        header = (
            "You are a strict 3-way classifier for scene-to-question relevance.\n"
            "Label each item as one of: yes / no / unknown.\n"
            "Use 'yes' when the scene reasonably indicates the condition in the question.\n"
            "Use 'no' when the scene reasonably indicates the opposite condition.\n"
            "Use 'unknown' only when the scene lacks enough evidence for either side."
        )
        body = "\n\n".join(
            f"[{i}] Scene:\n{item['scene']}\n\nQuestion:\n{item['question']}"
            for i, item in enumerate(items)
        )
        prompt = f"""{header}

Return JSON only in the format:
{{
  "labels": [
    {{"id": 0, "label": "yes|no|unknown"}}
  ]
}}

Items:
{body}
"""
        for _ in range(3):
            try:
                resp = oai_client.chat.completions.create(
                    model=model_name, temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = resp.choices[0].message.content
                # Parse JSON
                candidates = re.findall(r"```json\s*(.*?)\s*```", content, re.DOTALL)
                if candidates:
                    parsed = json.loads(candidates[0].strip())
                else:
                    parsed = json.loads(content.strip())
                labels_data = sorted(parsed.get("labels", []), key=lambda x: x.get("id", 999))
                labels = [item.get("label", "unknown").lower() for item in labels_data]
                if len(labels) == len(items):
                    label_map = {"yes": True, "no": False, "unknown": None}
                    return [label_map.get(l, None) for l in labels]
            except Exception:
                pass
        return [None] * len(items)

    return check_fn


def generate(model, tok, prompt: str, max_new_tokens=128, temperature=0.2) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=8,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen_tokens = out[:, inputs["input_ids"].shape[1] :]
    return tok.decode(gen_tokens[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--adapted_cdt_dir", default=None)
    ap.add_argument("--cdt_pkl", default=None, help="Original CDT pickle for base_cdt traverse")
    ap.add_argument("--group", required=True)
    ap.add_argument("--group_id", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--discriminator_path", default="KomeijiForce/deberta-v3-base-rp-nli")
    ap.add_argument("--discriminator_backend", default="openai", choices=["local", "openai"],
                     help="Use 'openai' for OpenAI-based gate classifier")
    ap.add_argument("--openai_discriminator_model", default="gpt-4.1-mini",
                     help="OpenAI model for gate classification when discriminator_backend=openai")
    ap.add_argument("--device_id", type=int, default=0)
    ap.add_argument("--profile_path", default=None, help="Path to profile .txt for profile mode")
    ap.add_argument("--modes", default="base,profile,base_cdt,adapted_cdt")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path(args.adapter_dir)
    adapted_dir = Path(args.adapted_cdt_dir) if args.adapted_cdt_dir else None

    # Load profile text if available
    profile_text = ""
    if args.profile_path and Path(args.profile_path).exists():
        profile_text = Path(args.profile_path).read_text(encoding="utf-8").strip()
    modes = [m.strip() for m in args.modes.split(",")]
    meta = json.loads((adapter_dir / "meta.json").read_text(encoding="utf-8"))

    need_cdt = any(m in modes for m in ("base_cdt", "adapted_cdt"))

    # Load gate classifier (only if CDT modes requested)
    check_fn = None
    cdt_pkg = None
    topic_key = None
    if need_cdt:
        if args.discriminator_backend == "openai":
            print(f"Loading OpenAI gate classifier ({args.openai_discriminator_model})...")
            check_fn = load_gate_classifier_openai(args.openai_discriminator_model)
        else:
            print("Loading gate classifier (DeBERTa)...")
            check_fn = load_gate_classifier(args.discriminator_path, args.device_id)

        # Load original CDT package
        assert args.cdt_pkl, "--cdt_pkl is required when running base_cdt or adapted_cdt modes"
        print(f"Loading CDT package from {args.cdt_pkl}...")
        cdt_pkg = load_cdt_pkl(args.cdt_pkl)
        topic_key = list(cdt_pkg["topic2cdt"].keys())[0]
        print(f"  topic: {topic_key}")

    # Load LM
    print(f"Loading LM {args.model}...")
    model, tok = load_lm(args.model)

    results_by_mode: Dict[str, list] = {m: [] for m in modes}

    # Phase-level iteration
    for phase_id, info in meta.items():
        if info["test"] == 0:
            continue
        test_path = adapter_dir / phase_id / "test.json"
        if not test_path.exists():
            continue
        test_data = json.loads(test_path.read_text(encoding="utf-8"))
        n_subs = len(info.get('subsections', []))
        print(f"\n--- {phase_id} ({len(test_data)} test, "
              f"{n_subs} subsections) ---")

        # Load adapted CDT for this phase
        adapted_cdt = None
        if adapted_dir is not None:
            ap_path = adapted_dir / f"{phase_id}.json"
            if ap_path.exists():
                adapted_cdt = json.loads(ap_path.read_text(encoding="utf-8"))

        for mode in modes:
            for item in tqdm(test_data, desc=mode):
                scene = item.get("history", "").strip()
                question = item.get("question", "")
                last_chars = item.get("last_character", [])

                r = item.copy()
                r["mode"] = mode
                r["phase"] = phase_id

                q_missing = (
                    not question
                    or str(question).strip().lower() in ("", "none")
                )
                if q_missing:
                    r["prediction"] = None
                    r["prompt"] = None
                    results_by_mode[mode].append(r)
                    continue

                # Build prompt per mode
                if mode == "base":
                    prompt = PROMPT_BASE.format(scene=scene, question=question)

                elif mode == "profile":
                    if profile_text:
                        prompt = PROMPT_BG.format(
                            background=profile_text, scene=scene, question=question
                        )
                    else:
                        prompt = PROMPT_BASE.format(scene=scene, question=question)

                elif mode == "base_cdt":
                    bg = collect_base_grounding(
                        scene, last_chars, args.group, cdt_pkg, check_fn
                    )
                    if bg.strip():
                        prompt = PROMPT_BG.format(
                            background=bg, scene=scene, question=question
                        )
                    else:
                        prompt = PROMPT_BASE.format(scene=scene, question=question)

                elif mode == "adapted_cdt":
                    cdt = adapted_cdt if adapted_cdt is not None else cdt_to_dict(
                        cdt_pkg["topic2cdt"][topic_key]
                    )
                    stmts = traverse_dict(cdt, scene, check_fn)
                    if stmts:
                        bg = f"# {topic_key}\n" + "\n".join(stmts)
                        prompt = PROMPT_BG.format(
                            background=bg, scene=scene, question=question
                        )
                    else:
                        prompt = PROMPT_BASE.format(scene=scene, question=question)

                else:
                    prompt = PROMPT_BASE.format(scene=scene, question=question)

                pred = generate(model, tok, prompt)
                r["prediction"] = pred or None
                r["prompt"] = prompt
                results_by_mode[mode].append(r)

    # Save
    for mode, results in results_by_mode.items():
        if not results:
            continue
        model_tag = Path(args.model).name.lower().replace("-", "_")
        fname = f"predictions_{model_tag}_{mode}_{args.group_id}.json"
        fpath = out / fname
        fpath.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {len(results)} predictions → {fpath}")


if __name__ == "__main__":
    main()
