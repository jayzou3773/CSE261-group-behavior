# CSE261 Group Behavior Modeling

A pipeline for learning interpretable organizational behavior models using **Codified Decision Trees (CDT)**. It extracts behavioral patterns from news articles and historical data, builds decision trees that capture how organizations act, and adapts them over time through phase-based temporal updates.

## Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `01_base_cdt.py` | Build a base CDT from training events using LLM-driven clustering and gate generation |
| 2a | `02a_compute_coverage.py` | Traverse gates and compute a coverage matrix over training data |
| 2b | `02b_adapt_phases.py` | Adapt the CDT per temporal phase (keep / delete / modify / add statements) |
| 3 | `03_run_inference_tree.py` | Run inference by traversing the CDT and generating predictions with an LLM |
| 4 | `04_run_eval_scores.py` | Score predictions against ground-truth using an LLM judge |

## Datasets

- **TechCrunch** (`techcrunch_dataset/`) — News articles for 15 tech companies (Adobe, Amazon, AMD, Anthropic, Apple, Google, Intel, Meta, Microsoft, Nvidia, OpenAI, Oracle, Salesforce, Tesla, xAI), split into temporal phases.
- **Wikipedia** (`wiki_data/`) — Organizational histories across 12 sectors (aerospace, automotive, education, entertainment, healthcare, etc.).

## Quick Start

### Prerequisites

- Python 3.7+
- OpenAI API key in a `.env` file (`OPENAI_API_KEY=...`)
- CUDA GPU recommended (falls back to CPU)

### Install Dependencies

```bash
pip install openai sentence-transformers transformers torch scikit-learn numpy tqdm python-dotenv
```

### Run the Pipeline

```bash
# 1. Build base CDT
python 01_base_cdt.py --group "OpenAI" --data_path techcrunch_dataset/openai/adapter_phase/all_train.json

# 2. Compute coverage
python 02a_compute_coverage.py \
  --base_cdt_pkl packages/OpenAI.cdt.v3.1.package.relation.pkl \
  --train_data techcrunch_dataset/openai/adapter_phase/all_train.json \
  --group "OpenAI" --output_dir techcrunch_dataset/openai/adapter_phase/adapted

# 3. Adapt per phase
python 02b_adapt_phases.py \
  --base_cdt_pkl packages/OpenAI.cdt.v3.1.package.relation.pkl \
  --data_dir techcrunch_dataset/openai/adapter_phase \
  --group "OpenAI" --phases phase_0 phase_1 phase_2 phase_3

# 4. Inference
python 03_run_inference_tree.py \
  --adapter_dir techcrunch_dataset/openai/adapter_phase \
  --cdt_pkl packages/OpenAI.cdt.v3.1.package.relation.pkl \
  --group "OpenAI"

# 5. Evaluate
python 04_run_eval_scores.py --input outputs/predictions.json
```

## Reference

Based on the Codified Decision Tree framework — see [arXiv:2601.10080](https://arxiv.org/abs/2601.10080).
