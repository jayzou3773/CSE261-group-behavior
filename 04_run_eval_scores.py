"""
Evaluate generated predictions using the scoring scheme from evaluator.py.

For each record, we ask an LLM judge (OpenAI chat model) to grade whether the
predicted action aligns with the ground-truth action. The judge returns A/B/C,
which we map to 100/50/0.

Input JSON is expected to be the output of the benchmark inference script and
should contain at least:
  - prediction (model output)
  - rewritten_action (ground truth)
  - context_summary / context / history (used as judge context)
  - group (used as group_name in the judge prompt)

Usage:
python src/evaluation/run_eval_scores.py \
  --input outputs/predictions_qwen_profile_walmart.json \
  --output results/predictions_qwen_profile_walmart_scored.json
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm


SCORE_MAP = {"entails": 100, "neutral": 50, "contradicts": 0}

# Globals required by the scoring function
character = None
eval_engine = None
client = None


def scoring(context, prediction, reference):
    
    score_instruction = f'''# Context
{context}

Your Response: {prediction}
Ground Truth: {reference}

Score the action of {character} in the response based on the ground truth.
- "entails": The ground truth entails the action of {character} in the response. (Following the same group logic.)
- "neutral": The ground truth is neutral to the action of {character} in the response. (Reflecting a different facet.)
- "contradicts": The ground truth contradicts the action of {character} in the response. (Following a contradicted group logic.)

''' + '''Output in json:
```json
{
"reasoning": "...",
"score": "entails/neutral/contradicts"
}
```'''

    resp = client.chat.completions.create(
        model=eval_engine,
        temperature=0.0,
        messages=[
            {"role": "user", "content": score_instruction},
        ],
    )
    content = resp.choices[0].message.content

    # Extract JSON block with reasoning and score
    try:
        parsed = json.loads(re.findall(r"```json\n(.*)?\n```", content, re.DOTALL)[0].strip())
    except Exception:
        parsed = {}

    word_map = {"entails": 100, "neutral": 50, "contradicts": 0}
    score_word = parsed.get("score", "").strip().lower()
    reasoning = parsed.get("reasoning")
    numeric = word_map.get(score_word)
    if numeric is None:
        for word, val in word_map.items():
            if word in (content or "").lower():
                numeric = val
                break

    return numeric, reasoning or content


def main() -> None:
    parser = argparse.ArgumentParser(description="Score predictions with the evaluator prompt.")
    parser.add_argument(
        "--input",
        default="src/inference/predictions_benchmark_qwen2_5_1_5b.json",
        help="JSON file with model predictions.",
    )
    parser.add_argument("--output", default="predictions_scored.json", help="Where to save scored output.")
    parser.add_argument("--model", default="gpt-4.1", help="Judge model name for OpenAI API.")
    parser.add_argument("--limit", type=int, default=0, help="Score at most this many records (0 = all).")
    args = parser.parse_args()

    load_dotenv(".env")
    global eval_engine, client
    eval_engine = args.model
    client = OpenAI()  # reads key from env

    records: List[Dict[str, Any]] = json.loads(Path(args.input).read_text(encoding="utf-8"))
    print(f"Loaded {len(records)} records from {args.input}")

    scored = []
    scores: List[int] = []
    limit = args.limit if args.limit and args.limit > 0 else len(records)

    for idx, item in enumerate(tqdm(records, desc="Scoring predictions")):
        if idx >= limit:
            break

        prediction = item.get("prediction")
        reference = item.get("rewritten_action")
        context = item.get("context_summary") or item.get("context") or item.get("history") or ""
        # set character for this item (used inside scoring)
        global character
        character = item.get("group") or item.get("company", "the group")

        # Skip if any critical piece is missing
        missing = (
            prediction is None
            or str(prediction).strip() == ""
            or reference is None
            or str(reference).strip().lower() == "none"
            or str(reference).strip() == ""
        )
        if missing:
            item["score"] = None
            item["score_reasoning"] = None
            scored.append(item)
            continue

        try:
            numeric, reasoning = scoring(context=context, prediction=str(prediction), reference=str(reference))
        except Exception as exc:
            print(f"[ERROR] scoring failed: {exc}")
            numeric = None
            reasoning = None
        item["score"] = numeric
        item["score_reasoning"] = reasoning
        scored.append(item)
        if numeric is not None:
            scores.append(numeric)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scored, ensure_ascii=False, indent=2), encoding="utf-8")

    total = len(scored)
    graded = len(scores)
    avg = sum(scores) / graded if graded else 0.0
    print(f"Saved scored records to {out_path}")
    print(f"Graded {graded}/{total} records | Avg score: {avg:.2f}")


if __name__ == "__main__":
    main()
