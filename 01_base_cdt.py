"""
CDT builder for group-behaviors inference JSON (03.json format),
mirroring the logic of Group-Modeling/Codified_Decision_Tree/codified_decision_tree.py
but adapted to fields: history -> scene, rewritten_action -> action, group -> character.

Output: packages/<group>.cdt.v3.1.package.relation.pkl
Topic is fixed to a single behavior tree; relation trees are skipped
because custom data lacks distinct other characters.

python src/cdt/cdt_from_inference_json.py \
  --data_path data/Walmart/benchmark_Walmart_train.json \
  --group "Walmart" \
  --env_path .env \
  --engine gpt-4.1 \
  --surface_embedder_path Qwen/Qwen3-Embedding-8B \
  --generator_embedder_path Qwen/Qwen3-8B \
  --discriminator_path KomeijiForce/deberta-v3-base-rp-nli \
  --device_id 0 \
  --debug


"""

import argparse
import concurrent.futures
import json
import os
import re
import pickle
import random
import shutil
import logging
from copy import deepcopy
from collections import defaultdict
from typing import List, Dict, Any
from datetime import datetime

from dotenv import load_dotenv
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from sklearn.cluster import KMeans
from tqdm import tqdm
from openai import OpenAI
import openai


# ----------------------------
# Arguments
# ----------------------------
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run CDT building on group-behaviors inference JSON"
    )

    parser.add_argument("--group", type=str, default="Delta Air Lines", help="Target group name (matches JSON `group` field)")
    parser.add_argument("--engine", type=str, default="gpt-4.1", help="OpenAI LLM engine")

    parser.add_argument(
        "--surface_backend",
        type=str,
        choices=["local", "openai"],
        default="openai",
        help="Embedding backend for surface/action representations.",
    )
    parser.add_argument(
        "--generator_backend",
        type=str,
        choices=["local", "openai"],
        default="openai",
        help="Embedding backend for generator/scene representations.",
    )
    parser.add_argument(
        "--discriminator_backend",
        type=str,
        choices=["local", "openai"],
        default="openai",
        help="Validation backend for yes/no/unknown classification.",
    )

    parser.add_argument("--discriminator_path", type=str, default="KomeijiForce/deberta-v3-base-rp-nli")
    parser.add_argument("--surface_embedder_path", type=str, default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument("--generator_embedder_path", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--openai_generator_embedding_model",
        type=str,
        default="text-embedding-3-large",
        help="OpenAI embedding model used when generator_backend=openai.",
    )
    parser.add_argument(
        "--openai_surface_embedding_model",
        type=str,
        default="text-embedding-3-large",
        help="OpenAI embedding model used when surface_backend=openai.",
    )
    parser.add_argument(
        "--openai_discriminator_model",
        type=str,
        default="gpt-4.1-mini",
        help="OpenAI model used when discriminator_backend=openai.",
    )
    parser.add_argument(
        "--openai_discriminator_prompt_style",
        type=str,
        choices=["conservative", "balanced"],
        default="balanced",
        help="Prompt style for OpenAI discriminator classification.",
    )
    parser.add_argument(
        "--openai_embed_batch_size",
        type=int,
        default=32,
        help="Batch size for OpenAI embedding API.",
    )
    parser.add_argument(
        "--openai_classify_batch_size",
        type=int,
        default=24,
        help="Batch size for OpenAI discriminator API.",
    )

    parser.add_argument("--max_depth", type=int, default=3)
    parser.add_argument("--threshold_accept", type=float, default=0.65)
    parser.add_argument("--threshold_reject", type=float, default=0.35)
    parser.add_argument("--threshold_filter", type=float, default=0.8)
    parser.add_argument(
        "--generator_max_length",
        type=int,
        default=0,
        help="Max token length for generator embedding encoding. <=0 means no truncation.",
    )
    parser.add_argument(
        "--classifier_max_length",
        type=int,
        default=0,
        help="Max token length for discriminator prompts. <=0 means no truncation.",
    )

    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--num_candidates", type=int, default=3, help="Number of CDT candidates to generate")
    parser.add_argument(
        "--num_selection_rounds",
        type=int,
        default=3,
        help="Number of LLM evaluation rounds with shuffled ordering to reduce position bias. Each round independently votes; majority wins.",
    )

    parser.add_argument("--data_path", default="../inference/03.json")
    parser.add_argument("--history_field", default="history")
    parser.add_argument("--action_field", default="rewritten_action")
    parser.add_argument("--group_field", default="group")
    parser.add_argument("--env_path", default=".env", help="Path to .env containing OPENAI_API_KEY")

    parser.add_argument("--output_dir", default="packages")
    parser.add_argument("--final_output_path", type=str, default='packages/', help="Specific path to save the ultimately selected CDT")
    parser.add_argument(
        "--log_file",
        type=str,
        default="",
        help="Optional log file path. If empty, auto-generate under <output_dir>/logs/.",
    )
    parser.add_argument("--debug", action="store_true", help="Print debug info")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature for generation (diversity)")
    
    return parser


args = build_arg_parser().parse_args()

group = args.group
engine = args.engine
temperature = args.temperature

surface_backend = args.surface_backend
generator_backend = args.generator_backend
discriminator_backend = args.discriminator_backend

discriminator_path = args.discriminator_path
surface_embedder_path = args.surface_embedder_path
generator_embedder_path = args.generator_embedder_path
openai_generator_embedding_model = args.openai_generator_embedding_model
openai_surface_embedding_model = args.openai_surface_embedding_model
openai_discriminator_model = args.openai_discriminator_model
openai_discriminator_prompt_style = args.openai_discriminator_prompt_style
openai_embed_batch_size = args.openai_embed_batch_size
openai_classify_batch_size = args.openai_classify_batch_size

max_depth = args.max_depth
threshold_accept = args.threshold_accept
threshold_reject = args.threshold_reject
threshold_filter = args.threshold_filter
generator_max_length_arg = args.generator_max_length
classifier_max_length_arg = args.classifier_max_length

device_id = args.device_id

load_dotenv(args.env_path if args.env_path else ".env")
openai.api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=openai.api_key)
DEBUG = args.debug

leave_bar = True


def _sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return cleaned if cleaned else "run"


def _resolve_log_path() -> str:
    if args.log_file:
        path = args.log_file
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(args.output_dir, "logs", f"cdt_{_sanitize_filename(group)}_{ts}.log")
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    return path


def _setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("cdt_builder")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG if DEBUG else logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


LOG_PATH = _resolve_log_path()
logger = _setup_logger(LOG_PATH)
logger.info(f"Logging to {LOG_PATH}")
logger.info(
    "Run args: group=%s, engine=%s, data_path=%s, output_dir=%s, max_depth=%d, "
    "threshold_accept=%.3f, threshold_reject=%.3f, threshold_filter=%.3f, "
    "openai_discriminator_prompt_style=%s, temperature=%.2f, num_candidates=%d",
    group,
    engine,
    args.data_path,
    args.output_dir,
    max_depth,
    threshold_accept,
    threshold_reject,
    threshold_filter,
    openai_discriminator_prompt_style,
    temperature,
    args.num_candidates,
)


def log(msg):
    logger.debug(msg)


def resolve_effective_max_length(requested: int, tokenizer, fallback: int, name: str) -> int:
    """
    Resolve a stable max_length:
    - use requested value when provided (>0), else fallback.
    - clamp to tokenizer.model_max_length when that value is reliable.
    """
    if not isinstance(requested, int) or requested <= 0:
        model_limit = getattr(tokenizer, "model_max_length", None)
        if isinstance(model_limit, int) and 0 < model_limit < 100000:
            logger.info(f"{name} max_length not specified; using tokenizer.model_max_length={model_limit}")
        else:
            logger.info(f"{name} max_length not specified; no truncation will be applied")
        return 0

    target = requested if isinstance(requested, int) and requested > 0 else fallback
    model_limit = getattr(tokenizer, "model_max_length", None)
    # Some tokenizers expose an effectively "infinite" sentinel (very large int).
    if isinstance(model_limit, int) and 0 < model_limit < 100000:
        if target > model_limit:
            logger.warning(f"{name} requested max_length {target} exceeds model_max_length {model_limit}; clamping")
        target = min(target, model_limit)
    return target


def build_tokenizer_kwargs(max_length: int) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "return_tensors": "pt",
        "padding": True,
    }
    if isinstance(max_length, int) and max_length > 0:
        kwargs["truncation"] = True
        kwargs["max_length"] = max_length
    else:
        kwargs["truncation"] = False
    return kwargs


# Models
device = torch.device(
    f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"
)
if device.type == "cpu":
    logger.warning("CUDA is unavailable. Falling back to CPU.")
else:
    logger.info(f"Using device: {device}")

surface_embedding = None
generator_embedding = None
generator_tokenizer = None
classifier = None
classifier_tokenizer = None

if surface_backend == "local":
    logger.info(f"Loading local surface embedder: {surface_embedder_path}")
    surface_embedding = SentenceTransformer(
        surface_embedder_path,
        device=str(device),
        model_kwargs={"torch_dtype": torch.float16 if device.type == "cuda" else torch.float32},
    )
else:
    logger.info(f"Using OpenAI surface embedder: {openai_surface_embedding_model}")

if generator_backend == "local":
    logger.info(f"Loading local generator embedder: {generator_embedder_path}")
    generator_tokenizer = AutoTokenizer.from_pretrained(generator_embedder_path)
    generator_tokenizer.padding_side = "left"
    if generator_tokenizer.pad_token_id is None and generator_tokenizer.eos_token_id is not None:
        # Ensure causal tokenizers without a native pad token can still batch with padding=True.
        generator_tokenizer.pad_token = generator_tokenizer.eos_token
    generator_embedding = AutoModelForCausalLM.from_pretrained(
        generator_embedder_path,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
else:
    logger.info(f"Using OpenAI generator embedder: {openai_generator_embedding_model}")

if discriminator_backend == "local":
    logger.info(f"Loading local discriminator: {discriminator_path}")
    classifier_tokenizer = AutoTokenizer.from_pretrained(discriminator_path)
    classifier = AutoModelForSequenceClassification.from_pretrained(discriminator_path).to(device)
else:
    logger.info(f"Using OpenAI discriminator model: {openai_discriminator_model}")

if generator_backend == "local":
    generator_max_length = resolve_effective_max_length(
        generator_max_length_arg, generator_tokenizer, fallback=2048, name="generator"
    )
else:
    generator_max_length = 0
    if generator_max_length_arg > 0:
        logger.warning("generator_max_length is ignored when generator_backend=openai.")

if discriminator_backend == "local":
    classifier_max_length = resolve_effective_max_length(
        classifier_max_length_arg, classifier_tokenizer, fallback=1024, name="classifier"
    )
else:
    classifier_max_length = 0
    if classifier_max_length_arg > 0:
        logger.warning("classifier_max_length is ignored when discriminator_backend=openai.")

log(f"Using max lengths -> generator: {generator_max_length}, classifier: {classifier_max_length}")
logger.info(
    "Backends => surface=%s, generator=%s, discriminator=%s",
    surface_backend,
    generator_backend,
    discriminator_backend,
)


def extract_json_obj(text: str) -> Dict[str, Any]:
    candidates = re.findall(r"```json(.*?)```", text, re.DOTALL)
    if candidates:
        for candidate in candidates:
            try:
                return json.loads(candidate.strip())
            except json.JSONDecodeError:
                continue

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError("Failed to parse JSON object from model response.")


def openai_embed_texts(texts: List[str], model: str, batch_size: int = 32) -> np.ndarray:
    vectors = []
    for idx in range(0, len(texts), batch_size):
        batch = texts[idx : idx + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        data = sorted(resp.data, key=lambda x: x.index)
        vectors.extend([item.embedding for item in data])
    emb = np.asarray(vectors, dtype=np.float32)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    return emb


def _classify_batch_openai(items: List[Dict[str, str]], mode: str) -> List[str]:
    if openai_discriminator_prompt_style == "conservative":
        scene_policy = (
            "Use 'yes' only when the scene clearly supports answering the question positively.\n"
            "Use 'no' only when the scene clearly implies a negative answer.\n"
            "Use 'unknown' when evidence is weak, missing, or ambiguous."
        )
        statement_policy = (
            "yes: the statement directly grounds the action.\n"
            "no: the action contradicts the statement.\n"
            "unknown: weak or indirect relation, or insufficient evidence.\n"
            "Be conservative: prefer 'unknown' over over-claiming 'yes'."
        )
    else:
        scene_policy = (
            "Use 'yes' when the scene reasonably indicates the condition in the question.\n"
            "Use 'no' when the scene reasonably indicates the opposite condition.\n"
            "Use 'unknown' only when the scene lacks enough evidence for either side."
        )
        statement_policy = (
            "yes: the statement gives a plausible, direct grounding for the action.\n"
            "no: the action materially conflicts with the statement.\n"
            "unknown: there is truly insufficient evidence to support either yes or no.\n"
            "Do not overuse 'unknown' if a reasonable yes/no judgment can be made."
        )

    if mode == "scene_gate":
        header = (
            "You are a strict 3-way classifier for scene-to-question relevance.\n"
            "Label each item as one of: yes / no / unknown.\n"
            f"{scene_policy}"
        )
        body = "\n\n".join(
            [
                f"[{i}] Scene:\n{item['scene']}\n\nQuestion:\n{item['question']}"
                for i, item in enumerate(items)
            ]
        )
    else:
        header = (
            "You are a strict 3-way classifier for statement grounding quality.\n"
            "Label each item as one of: yes / no / unknown.\n"
            f"{statement_policy}"
        )
        body = "\n\n".join(
            [
                f"[{i}] Group: {item['group']}\nAction: {item['action']}\nStatement: {item['statement']}"
                for i, item in enumerate(items)
            ]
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
        response = generate(prompt, engine=openai_discriminator_model, temperature=0.0)
        try:
            parsed = extract_json_obj(response)
            labels_data = parsed.get("labels", [])
            if not isinstance(labels_data, list):
                raise ValueError("labels field is not a list")
            labels_data.sort(key=lambda x: x.get("id", 999))
            labels = [item.get("label", "unknown").lower() for item in labels_data]
            if len(labels) == len(items):
                return labels
        except Exception as exc:
            logger.warning(f"OpenAI discriminator parse error: {exc}")
    logger.warning("OpenAI discriminator failed after retries; fallback to 'unknown'.")
    return ["unknown"] * len(items)


scene_classify_cache: Dict[str, str] = {}
statement_classify_cache: Dict[str, str] = {}


# ----------------------------
# Core functions (mirroring original CDT)
# ----------------------------
def generate(prompt, engine=None, temperature=1e-8):
    model_name = engine or args.engine
    last_exc = None
    for attempt in range(1, 4):
        try:
            response = client.responses.create(
                model=model_name,
                temperature=temperature,
                input=[{"role": "user", "content": prompt}],
            ).output_text
            return response
        except Exception as exc:
            logger.warning(f"OpenAI request failed (attempt {attempt}/3): {exc}")
            last_exc = exc
    raise RuntimeError(f"OpenAI request failed after retries for model={model_name}: {last_exc}")


def load_ar_pairs(group_name: str):
    data = json.load(open(args.data_path))
    pairs = []
    last_character = []
    all_actions = []
    for item in data:
        if item.get(args.group_field) != group_name:
            continue
        history = (item.get(args.history_field) or "").strip()
        action = (item.get(args.action_field) or "").strip()
        if not history or not action:
            continue
        all_actions.append(action)
        scene = history  # direct mapping
        pairs.append({"scene": scene, "action": action, "characters": [group_name], "last_character": last_character})
        last_character = [group_name]
    log(f"Loaded {len(pairs)} pairs for group '{group_name}'")
    # Previously we split the data into train/test; now we consume the provided dataset as-is (assumed train).
    return pairs


def generative_encode(texts):
    if generator_backend == "openai":
        return openai_embed_texts(texts, openai_generator_embedding_model, batch_size=openai_embed_batch_size)

    with torch.no_grad():
        embedding = generator_embedding(
            **generator_tokenizer(texts, **build_tokenizer_kwargs(generator_max_length)).to(device),
            output_hidden_states=True,
        ).hidden_states[-1][:, -1]
        embedding = F.normalize(embedding, p=2, dim=1)
    return embedding.detach().cpu().numpy()


def surface_encode(texts):
    if surface_backend == "openai":
        return openai_embed_texts(texts, openai_surface_embedding_model, batch_size=openai_embed_batch_size)

    embedding = surface_embedding.encode(texts, convert_to_tensor=True)
    embedding = F.normalize(embedding, p=2, dim=1)
    return embedding.detach().cpu().numpy()


def _cluster_once(group_name, pairs, guide_suffix, n_in_cluster_case, n_in_cluster_sample, n_max_cluster=8, bs=8):
    """Run one round of dual-embedding KMeans clustering with a given guide_suffix."""
    actions = [pair["action"] for pair in pairs]
    scenes = [pair["scene"] for pair in pairs]

    document_embeddings = []
    for idx in tqdm(range(0, len(actions), bs), desc="Embedding...", leave=leave_bar):
        scenes_batch = [scene + f"\n\n{guide_suffix}" for scene in scenes[idx : idx + bs]]
        actions_batch = actions[idx : idx + bs]
        document_embeddings.append(
            np.concatenate([generative_encode(scenes_batch), surface_encode(actions_batch)], -1)
        )
    document_embeddings = np.concatenate(document_embeddings, 0)

    n_clusters = min(int(np.ceil(document_embeddings.shape[0] / n_in_cluster_case)), n_max_cluster)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(document_embeddings)
    centroids = kmeans.cluster_centers_

    clusters = []
    sampled_indices = set()
    for centroid in centroids:
        distances = (((document_embeddings - centroid) ** 2).sum(-1)) ** 0.5
        cluster = []
        for idx in distances.argsort(-1)[:n_in_cluster_sample]:
            cluster.append(pairs[idx])
            sampled_indices.add(idx)
        clusters.append(cluster)
    log(f"Clustered into {len(clusters)} clusters with guide '{guide_suffix[:50]}...', sampled {len(sampled_indices)} unique events")
    return clusters, sampled_indices


# Predefined guide suffixes: each primes the embedding to emphasize a different
# behavioral dimension.  {group} is replaced with the actual group name at runtime.
GUIDE_SUFFIXES = [
    "Thus, {group} decides to",                  # positive: action prediction
    "As a result, {group}'s priority shifts to",  # positive: priority change
    "Because of this, {group} avoids",            # negative: what they avoid
    "This makes {group} unlikely to",             # negative: what they won't do
]


def select_cluster_centers(group_name, pairs, n_in_cluster_case, n_in_cluster_sample, n_max_cluster=8, bs=8, n_rounds=None):
    """Multi-round clustering with predefined guide suffixes.
    Each round re-embeds ALL events with a different suffix and clusters independently."""
    suffixes = [s.format(group=group_name) for s in GUIDE_SUFFIXES]
    if n_rounds is None:
        n_rounds = len(suffixes)
    else:
        n_rounds = min(n_rounds, len(suffixes))

    all_clusters = []
    all_sampled_indices = set()

    for rnd in range(n_rounds):
        suffix = suffixes[rnd]
        clusters, sampled = _cluster_once(
            group_name, pairs, suffix,
            n_in_cluster_case, n_in_cluster_sample, n_max_cluster, bs
        )
        all_clusters.extend(clusters)
        all_sampled_indices.update(sampled)
        log(f"Round {rnd+1} ({suffix[:50]}...) coverage: {len(all_sampled_indices)}/{len(pairs)} events")

    log(f"Multi-round clustering done: {len(all_clusters)} total clusters, {len(all_sampled_indices)}/{len(pairs)} events covered ({len(all_sampled_indices)/len(pairs)*100:.1f}%)")
    return all_clusters


def check_scene(texts, questions):
    if discriminator_backend == "local":
        prompts = [
            f"Scene: {text}\n\nQuestion: {question}\n\nDirectly answer only yes/no/unknown."
            for text, question in zip(texts, questions)
        ]
        with torch.no_grad():
            logits = classifier(**classifier_tokenizer(prompts, **build_tokenizer_kwargs(classifier_max_length)).to(device)).logits
            choices = logits.argmax(-1)
        return [[False, None, True][choice.item()] for choice in choices]

    items = [{"scene": text, "question": question} for text, question in zip(texts, questions)]
    labels = [None] * len(items)
    uncached_indices = []
    uncached_items = []
    for idx, item in enumerate(items):
        key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key in scene_classify_cache:
            labels[idx] = scene_classify_cache[key]
        else:
            uncached_indices.append(idx)
            uncached_items.append(item)

    for start in range(0, len(uncached_items), openai_classify_batch_size):
        chunk_items = uncached_items[start : start + openai_classify_batch_size]
        chunk_indices = uncached_indices[start : start + openai_classify_batch_size]
        chunk_labels = _classify_batch_openai(chunk_items, mode="scene_gate")
        for idx, item, label in zip(chunk_indices, chunk_items, chunk_labels):
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            scene_classify_cache[key] = label
            labels[idx] = label

    label_map = {"yes": True, "no": False, "unknown": None}
    return [label_map.get(label, None) for label in labels]


def check_statement_probs(group_name, actions, statements):
    if discriminator_backend == "local":
        prompts = [
            f"""Group: {group_name}

Action: {action}

Statement: {statement}

Question: Does the statement provide correct grounding, which directly supports the group to take the action?

yes: the action involves direct information from the statement.

no: the action indicates the statement's assertion is not always correctly.

unknown: the action is irrelevant to the statement or the causal relationship cannot be determined

Directly answer only yes/no/unknown."""
            for action, statement in zip(actions, statements)
        ]
        with torch.no_grad():
            logits = classifier(**classifier_tokenizer(prompts, **build_tokenizer_kwargs(classifier_max_length)).to(device)).logits
            probs = logits.softmax(-1).sum(0).detach().cpu().numpy()
        return probs

    items = [
        {"group": group_name, "action": action, "statement": statement}
        for action, statement in zip(actions, statements)
    ]
    labels = [None] * len(items)
    uncached_indices = []
    uncached_items = []
    for idx, item in enumerate(items):
        key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key in statement_classify_cache:
            labels[idx] = statement_classify_cache[key]
        else:
            uncached_indices.append(idx)
            uncached_items.append(item)

    for start in range(0, len(uncached_items), openai_classify_batch_size):
        chunk_items = uncached_items[start : start + openai_classify_batch_size]
        chunk_indices = uncached_indices[start : start + openai_classify_batch_size]
        chunk_labels = _classify_batch_openai(chunk_items, mode="statement_grounding")
        for idx, item, label in zip(chunk_indices, chunk_items, chunk_labels):
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            statement_classify_cache[key] = label
            labels[idx] = label

    counts = np.zeros(3, dtype=np.float32)  # [False, None, True]
    for label in labels:
        if label == "no":
            counts[0] += 1
        elif label == "unknown":
            counts[1] += 1
        elif label == "yes":
            counts[2] += 1
    return counts


def make_hypothesis(cluster, group_name, goal_topic, established_statements, gate_path, k=3):
    action_scene_context = "\n\n".join(
        [f"# Scene:\n{pair['scene']}\n# Action:\n{pair['action']}" for pair in cluster]
    )
    established_statement_verbalized = "\n".join(established_statements) if len(established_statements) > 0 else "N/A"
    gate_path_verbalized = "\n".join(gate_path) if len(gate_path) > 0 else "N/A"

    prompt = f"""# Scene-Action Pairs
{action_scene_context}

# Established Statements
{established_statement_verbalized}

# Already Proposed Common Points
{gate_path_verbalized}

# Task

Your task is to build the grounding logic for an AI system to understand the behavior of {group_name} (Current topic: "{goal_topic}"), assert the AI system has no prior knowledge of {group_name}.
To do this, please propose hypotheses for the general behavior logic of {group_name} based on the given action-scene pairs, complete the task step by step:

1. What's the main feature of {group_name}'s behavior  (Focus on the current topic: "{goal_topic}") shown in the given scene-action pairs, **other than the already established statements**?

2. Summarize {k} potential common points (grounding statements) of the actions taken by {group_name} in the given scenes about the focused topic: "{goal_topic}", **which is other than the already established statements**.
- The grounding statements should be general, avoiding too specific action descriptions.
- Consider the grounding statements in a general way.
- The grounding statements should be concise, informative, and general sentences.
- Never be assertive! Always make objective description of the character rather than making assertive causal relations.
- Keep each statement decision-relevant: it should explain *why this subset of actions* happens, not just a broad institutional slogan.

3. Summarize {k} potential common points of the given scenes that trigger each behavior, **which should be different from already proposed common points.**
- The question should be simple, not ambiguous, and specific to a subset of scenes rather than always applicable.
- Focus on the **next action** when asking! Don't ask whether certain event is involved, instead ask whether the scene might trigger potential behavior for {group_name}'s **next action**.
- Directly include "{group_name}'s next action" in the question!
- Make each question selective (rough target 20%-70% scene coverage), avoid near-universal questions.
- Use observable scene conditions (governance constraints, funding pressure, political climate, student demand, reputational stakes).

4. Output the hypothesized scene-action triggers in the following format:
```python
action_hypotheses = []  # A list of grounding statements (strings)
scene_check_hypotheses = []  # A list of syntactically complete questions to check the given scene (always mentioning {group_name})
```
"""

    for _ in range(3):
        response = generate(prompt, temperature=temperature)
        try:
            code_str = re.findall("```python(.*?)```", response, re.DOTALL)[0].strip()
            local_vars = {}
            exec(code_str, globals(), local_vars)
            action_hypotheses = local_vars["action_hypotheses"]
            scene_check_hypotheses = local_vars["scene_check_hypotheses"]

            # Normalize: accept both str and dict formats
            action_hypotheses = [
                item.get("statement", item) if isinstance(item, dict) else item
                for item in action_hypotheses
            ]

            return action_hypotheses, scene_check_hypotheses
        except Exception as exc:
            logger.warning(f"Failed to parse hypothesis output: {exc}")

    raise RuntimeError("Failed to parse hypothesis output after retries.")


def validate_hypothesis(group_name, pairs, hypothesized_question, hypothesized_action, bs=64):
    res = defaultdict(int)
    filtered_pairs = []
    relevance_all = []

    for idx in tqdm(range(0, len(pairs), bs), desc="Filtering Scenes...", leave=leave_bar):
        pairs_batch = pairs[idx : idx + bs]
        scenes, actions = [pair["scene"] for pair in pairs_batch], [pair["action"] for pair in pairs_batch]
        if hypothesized_question is None:
            relevance = [True for _ in pairs_batch]
        else:
            relevance = check_scene(scenes, [hypothesized_question for _ in pairs_batch])
        relevance_all.extend(relevance)

    for pair, rel in zip(pairs, relevance_all):
        if rel:
            filtered_pairs.append(pair)
        else:
            res["Irrelevant"] += 1.0

    for idx in tqdm(range(0, len(filtered_pairs), bs), desc="Validating Statements...", leave=leave_bar):
        pairs_batch = filtered_pairs[idx : idx + bs]
        scenes, actions = [pair["scene"] for pair in pairs_batch], [pair["action"] for pair in pairs_batch]
        score = check_statement_probs(group_name, actions, [hypothesized_action for _ in pairs_batch])
        res["False"] += score[0]
        res["None"] += score[1]
        res["True"] += score[2]

    return res, filtered_pairs


def summarize_triggers(group_name, gates, statement_candidates):
    paired_hypotheses = [
        {
            "scene_check_hypothesis": gate,
            "action_hypothesis": statement_candidate,
        }
        for gate, statement_candidate in zip(gates, statement_candidates)
    ]

    n_input = len(paired_hypotheses)
    # Dynamic target: keep up to 8, but scale with input size
    n_target = min(8, max(4, n_input // 3))

    if n_input > n_target:
        boost_prompt = f"""
# Task: Summarize & Compress Scene–Action Hypothesis Pairs

You are given a list of {n_input} paired hypotheses. Each pair contains:
- "scene_check_hypothesis": a question about {group_name}'s next action
- "action_hypothesis": a general behavioral grounding statement about {group_name}

Input pairs:
{json.dumps(paired_hypotheses, ensure_ascii=False, indent=2)}

## Goal
Produce a rewritten, deduplicated, and compressed set of pairs that capture the **most important** and **most general** behavioral grounding logic for {group_name}.

You should output between {n_target} and {min(n_target + 4, n_input)} pairs — use your judgment to keep as many **meaningfully distinct** pairs as needed, but merge or drop redundant ones.

Rewriting is allowed and encouraged to increase:
- generality
- coverage across different subsets of scenes
- clarity
- non-assertiveness

## Selection Principles (prioritized)
1. **Coverage**: The pairs should collectively cover the widest range of distinct behavioral patterns and distinct scene triggers.
2. **Centrality**: Prefer pairs that reflect recurring or core behaviors across many scene-action pairs.
3. **Specificity without overfitting**: Keep statements general; only keep a specific skill/ability if it appears repeatedly and broadly.
4. **Non-redundancy**: Each pair must represent a meaningfully different behavior/trigger from the others.
5. **Pair coherence**: The scene_check_hypothesis must plausibly test for the corresponding action_hypothesis (do not mismatch them).
6. **Gate selectivity**: Prefer scene_check_hypothesis that are neither almost always true nor almost always false.

## Output Format (JSON only)
```json
{{
  "pairs": [
    {{
      "scene_check_hypothesis": "...",
      "action_hypothesis": "..."
    }}
  ]
}}
```
"""
        for _ in range(3):
            response = generate(boost_prompt)
            try:
                paired_hypotheses = extract_json_obj(response)["pairs"]
                break
            except Exception as exc:
                logger.warning(f"Failed to parse summarize_triggers output: {exc}")
        if not paired_hypotheses:
            logger.warning("summarize_triggers failed; using empty list")

    gates = [pair["scene_check_hypothesis"] for pair in paired_hypotheses]
    statement_candidates = [pair["action_hypothesis"] for pair in paired_hypotheses]
    return gates, statement_candidates


class CDT_Node:
    def __init__(
        self,
        group_name,
        goal_topic,
        pairs,
        built_statements=None,
        depth=1,
        established_statements=None,
        gate_path=None,
        max_depth=3,
        threshold_accept=0.8,
        threshold_reject=0.5,
        threshold_filter=0.8,
    ):
        if established_statements is None:
            established_statements = []
        if gate_path is None:
            gate_path = []

        self.statements = []
        self.gates = []
        self.children = []
        self.depth = depth

        if built_statements is not None:
            assert pairs is None
            self.statements = built_statements
        elif len(pairs) <= 8 or self.depth > max_depth:
            pass
        else:
            clusters = select_cluster_centers(
                group_name,
                pairs,
                n_in_cluster_case=16,
                n_in_cluster_sample=8,
                n_max_cluster=8,
                bs=8,
            )
            statement_candidates, gates = [], []

            # Parallel hypothesis generation (IO-bound LLM calls)
            from concurrent.futures import ThreadPoolExecutor, as_completed
            def _make_hyp(cluster):
                return make_hypothesis(
                    cluster, group_name, goal_topic,
                    established_statements + self.statements, gate_path
                )

            with ThreadPoolExecutor(max_workers=min(8, len(clusters))) as executor:
                futures = {executor.submit(_make_hyp, c): i for i, c in enumerate(clusters)}
                results = [None] * len(clusters)
                for fut in tqdm(as_completed(futures), total=len(clusters), desc="Making Hypotheses...", leave=leave_bar):
                    idx = futures[fut]
                    results[idx] = fut.result()

            for stmts, gts in results:
                statement_candidates.extend(stmts)
                gates.extend(gts)

            # Save pre-summarize pairs for debugging
            pre_summarize_pairs = [
                {"gate": g, "statement": s}
                for g, s in zip(gates, statement_candidates)
            ]
            log(f"Pre-summarize: {len(pre_summarize_pairs)} pairs from {len(clusters)} clusters")

            gates, statement_candidates = summarize_triggers(
                group_name, gates, statement_candidates
            )

            # Save post-summarize pairs for debugging
            post_summarize_pairs = [
                {"gate": g, "statement": s}
                for g, s in zip(gates, statement_candidates)
            ]
            debug_path = os.path.join(args.output_dir, f"_debug_summarize_depth{depth}.json")
            with open(debug_path, "w", encoding="utf-8") as _df:
                json.dump({"pre_summarize": pre_summarize_pairs, "post_summarize": post_summarize_pairs}, _df, ensure_ascii=False, indent=2)
            log(f"Hypothesis pairs after summarize: {len(statement_candidates)} (debug saved to {debug_path})")
            global_statements, gated_statements = [], []
            remained_gates = []

            for gate, statement_candidate in zip(gates, statement_candidates):
                res, _ = validate_hypothesis(group_name, pairs, None, statement_candidate)
                correctness = res["True"] / (res["True"] + res["False"] + 1e-8) + 1e-8
                log(f"Gate=None validate correctness={correctness:.3f} for statement: {statement_candidate[:80]}")
                if correctness >= threshold_accept:
                    global_statements.append(statement_candidate)
                else:
                    gated_statements.append(statement_candidate)
                    remained_gates.append(gate)

            self.statements.extend(global_statements)

            for gate, statement_candidate in zip(remained_gates, gated_statements):
                res, filtered_pairs = validate_hypothesis(group_name, pairs, gate, statement_candidate)
                correctness = res["True"] / (res["True"] + res["False"] + 1e-8) + 1e-8
                broadness = 1 - res["Irrelevant"] / sum(res.values())
                log(f"Gate validate correctness={correctness:.3f}, broadness={broadness:.3f} for gate: {gate[:80]}")
                if broadness <= threshold_filter:
                    if correctness <= threshold_reject:
                        continue
                    elif correctness >= threshold_accept:
                        self.gates.append(gate)
                        self.children.append(
                            CDT_Node(
                                group_name,
                                goal_topic,
                                None,
                                built_statements=[statement_candidate],
                                depth=depth + 1,
                                established_statements=established_statements + self.statements,
                                gate_path=gate_path + [gate],
                                max_depth=max_depth,
                                threshold_accept=threshold_accept,
                                threshold_reject=threshold_reject,
                                threshold_filter=threshold_filter,
                            )
                        )
                    else:
                        self.gates.append(gate)
                        self.children.append(
                            CDT_Node(
                                group_name,
                                goal_topic,
                                filtered_pairs,
                                depth=depth + 1,
                                established_statements=established_statements + self.statements,
                                gate_path=gate_path + [gate],
                                max_depth=max_depth,
                                threshold_accept=threshold_accept,
                                threshold_reject=threshold_reject,
                                threshold_filter=threshold_filter,
                            )
                        )

    def traverse(self, scene):
        statements = deepcopy(self.statements)
        for gate, child in zip(self.gates, self.children):
            if check_scene([scene], [gate])[0]:
                statements.extend(child.traverse(scene))
        return statements


def tree_stats(node):
    node_count = 1
    edge_count = len(node.children)
    max_depth_seen = node.depth
    for child in node.children:
        child_nodes, child_edges, child_depth = tree_stats(child)
        node_count += child_nodes
        edge_count += child_edges
        max_depth_seen = max(max_depth_seen, child_depth)
    return node_count, edge_count, max_depth_seen


def count_cdt_features(node, _is_root=True):
    """Recursively count structural features of a CDT tree.

    Returns:
        total_statements (int): All statement strings across every node.
        total_gates     (int): All gate strings across every node.
        gated_statements(int): Statements that live inside a gated (non-root) node.
    """
    total_statements = len(node.statements)
    total_gates = len(node.gates)
    # Statements at root are unconditional; statements below root are gated.
    gated_statements = 0 if _is_root else len(node.statements)
    for child in node.children:
        cs, cg, cgated = count_cdt_features(child, _is_root=False)
        total_statements += cs
        total_gates += cg
        gated_statements += cgated
    return total_statements, total_gates, gated_statements


def score_cdt_structure(node):
    """Continuous structural richness score.

    Weights reflect the ordering:
      no gates < gates with no sub-statements < gates + sub-statements < many of both

    gates are weighted most (10), followed by gated statements (8),
    then all statements (1) as a minor tiebreaker.
    """
    total_stmts, total_gates, gated_stmts = count_cdt_features(node)
    return total_gates * 10 + gated_stmts * 8 + total_stmts * 1


# ----------------------------
# Build trees and Select Best
# ----------------------------

def verbalize_node(node, indent=0, lines=None):
    if lines is None:
        lines = []
    pad = "  " * indent
    if node.statements:
        lines.append(f"{pad}- statements:")
        for s in node.statements:
            lines.append(f"{pad}  • {s}")
    for gate, child in zip(node.gates, node.children):
        if _is_empty_node(child):
            continue
        lines.append(f"{pad}- gate: {gate}")
        verbalize_node(child, indent + 1, lines)
    return lines


def _is_empty_node(node):
    """Check if a node and all its descendants have no statements."""
    if node.statements:
        return False
    return all(_is_empty_node(c) for c in node.children)


def node_to_dict(node):
    """Convert CDT_Node to a JSON-serializable dict, filtering empty children."""
    filtered = [(g, c) for g, c in zip(node.gates, node.children) if not _is_empty_node(c)]
    return {
        "statements": node.statements,
        "gates": [g for g, _ in filtered],
        "children": [node_to_dict(c) for _, c in filtered],
    }

pairs = load_ar_pairs(group)
log(f"Training pairs count: {len(pairs)}")

candidates = []
candidate_texts = []
goal_topic = f"{group}'s behavior"

# Make output directories
os.makedirs(args.output_dir, exist_ok=True)
md_dir = os.path.dirname(args.output_dir)
if os.path.basename(md_dir) == "packages":
    md_dir = os.path.join(os.path.dirname(md_dir), "md")
else:
    md_dir = os.path.join(os.path.dirname(args.output_dir), "md") # fallback
os.makedirs(md_dir, exist_ok=True)


def _worker_init():
    """Called once in each worker process: drop file log handlers to avoid
    multiple processes writing to the same log file simultaneously."""
    _wlog = logging.getLogger("cdt_builder")
    for _h in list(_wlog.handlers):
        if isinstance(_h, logging.FileHandler):
            _wlog.removeHandler(_h)


def _build_one_candidate(run_idx: int):
    """Build a single CDT candidate inside a worker process.

    Relies on module-level globals (group, goal_topic, pairs, args, md_dir,
    max_depth, threshold_*) which are inherited via fork on Linux.
    Returns (run_idx, candidate_path, verbalized_text).
    """
    _worker_init()
    print(f"\n=== Generating Candidate {run_idx + 1}/{args.num_candidates} ===", flush=True)
    logger.info("Starting generation of candidate %d/%d", run_idx + 1, args.num_candidates)

    cdt_tree = CDT_Node(
        group,
        goal_topic,
        pairs,
        max_depth=max_depth,
        threshold_accept=threshold_accept,
        threshold_reject=threshold_reject,
        threshold_filter=threshold_filter,
    )

    # Log tree stats
    nodes, edges, depth_seen = tree_stats(cdt_tree)
    logger.info(
        "Built CDT candidate %d: nodes=%d, edges=%d, max_depth_seen=%d, root_statements=%d, root_gates=%d",
        run_idx + 1, nodes, edges, depth_seen,
        len(cdt_tree.statements), len(cdt_tree.gates),
    )

    # Save candidate immediately
    candidate_path = os.path.join(args.output_dir, f"{group}_run{run_idx + 1}.cdt.v3.1.package.relation.pkl")
    topic2cdt = {goal_topic: cdt_tree}
    rel_topic2cdt = {}
    with open(candidate_path, "wb") as f:
        pickle.dump({"topic2cdt": topic2cdt, "rel_topic2cdt": rel_topic2cdt}, f)
    print(f"Saved candidate {run_idx + 1} to {candidate_path}", flush=True)
    logger.info("Saved candidate %d to %s", run_idx + 1, candidate_path)

    # Save JSON
    json_path = candidate_path.replace(".pkl", ".json")
    cdt_dict = node_to_dict(cdt_tree)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(cdt_dict, f, ensure_ascii=False, indent=2)
    print(f"Saved CDT JSON to {json_path}", flush=True)

    # Verbalize
    lines = [f"# Candidate {run_idx + 1} CDT Verbalization", "", f"## {goal_topic}"]
    verbalize_node(cdt_tree, lines=lines)
    text = "\n".join(lines)

    md_path = os.path.join(md_dir, f"{group}_run{run_idx + 1}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text)

    return run_idx, candidate_path, text


# Generate candidates. Use process pool only when all backends are OpenAI (no
# local CUDA models), otherwise run sequentially to avoid CUDA fork errors.
_use_local = surface_backend == "local" or generator_backend == "local" or discriminator_backend == "local"
if _use_local or args.num_candidates == 1:
    logger.info(
        "Generating %d candidates sequentially (local GPU models loaded).",
        args.num_candidates,
    )
    for _i in range(args.num_candidates):
        _run_idx, _cpath, _ctext = _build_one_candidate(_i)
        candidates.append(_cpath)
        candidate_texts.append(_ctext)
        logger.info("Candidate %d collected.", _run_idx + 1)
else:
    _pool_workers = min(3, args.num_candidates)
    logger.info(
        "Generating %d candidates with ProcessPoolExecutor (max_workers=%d)",
        args.num_candidates, _pool_workers,
    )
    _results: list = [None] * args.num_candidates
    with concurrent.futures.ProcessPoolExecutor(max_workers=_pool_workers) as _pool:
        _futures = {_pool.submit(_build_one_candidate, i): i for i in range(args.num_candidates)}
        for _fut in concurrent.futures.as_completed(_futures):
            _run_idx, _cpath, _ctext = _fut.result()
            _results[_run_idx] = (_cpath, _ctext)
            logger.info("Candidate %d collected from worker.", _run_idx + 1)

    for _cpath, _ctext in _results:
        candidates.append(_cpath)
        candidate_texts.append(_ctext)

# Log final cache statistics (caches live in the main process only at this point)
logger.info(
    "OpenAI cache sizes (main process): scene=%d, statement=%d",
    len(scene_classify_cache),
    len(statement_classify_cache),
)


# ----------------------------
# Selection Step
# ----------------------------

def _run_llm_selection_round(candidate_texts_local, group_name, shuffled_indices):
    """Run one LLM selection round over candidates in the order given by shuffled_indices.

    Returns the *original* 0-based index of the LLM-chosen best candidate,
    or None if parsing fails.
    """
    n = len(shuffled_indices)
    prompt = (
        f"I have generated {n} candidate Codified Decision Trees (CDTs) intended to "
        f"model the behavior of the group \"{group_name}\".\n"
        "Please evaluate them and select the best one based on:\n"
        "1. Coherence and logic of the decision flow.\n"
        "2. Generalized understanding of the group's behavior (avoiding overfitting to specific trivial details).\n"
        "3. Clarity and meaningfulness of the gates (questions) and statements (behaviors).\n\n"
        "Here are the candidates:\n\n"
    )
    for position, orig_idx in enumerate(shuffled_indices):
        prompt += f"\n--- CANDIDATE {position + 1} ---\n{candidate_texts_local[orig_idx]}\n"

    prompt += (
        "\n\nTask:\n"
        "1. Analyze the strengths and weaknesses of each candidate briefly.\n"
        "2. Select the single best candidate.\n"
        "3. Output your choice in the following JSON format:\n"
        "```json\n"
        "{\n"
        '  "best_candidate_index": <1-based position in the list above, e.g. 1>,\n'
        '  "reasoning": "<your reasoning here>"\n'
        "}\n"
        "```\n"
    )
    try:
        response = generate(prompt, engine=engine)
        result = json.loads(re.findall(r"```json(.*?)```", response, re.DOTALL)[0].strip())
        position_chosen = int(result["best_candidate_index"]) - 1  # convert to 0-based position
        if 0 <= position_chosen < n:
            return shuffled_indices[position_chosen], result.get("reasoning", "")
    except Exception as exc:
        logger.warning("LLM selection round failed: %s", exc)
    return None, ""


if len(candidate_texts) > 1:
    print("\n=== Selecting Best Candidate ===")

    # ------------------------------------------------------------------
    # 1. Compute structural richness score for every candidate
    # ------------------------------------------------------------------
    structural_scores = []
    for i, cand_path in enumerate(candidates):
        with open(cand_path, "rb") as _f:
            _pkg = pickle.load(_f)
        _tree = list(_pkg["topic2cdt"].values())[0]
        _score = score_cdt_structure(_tree)
        structural_scores.append(_score)
        logger.info(
            "Structural score for candidate %d: %.1f "
            "(total_stmts=%d, total_gates=%d, gated_stmts=%d)",
            i + 1,
            _score,
            *count_cdt_features(_tree),
        )
    print("Structural scores:", {i + 1: s for i, s in enumerate(structural_scores)})

    # ------------------------------------------------------------------
    # 2. Multi-round LLM voting with randomised candidate ordering
    # ------------------------------------------------------------------
    num_rounds = args.num_selection_rounds
    vote_tallies = [0] * len(candidate_texts)
    round_reasonings = []

    orig_indices = list(range(len(candidate_texts)))
    for rnd in range(num_rounds):
        shuffled = random.sample(orig_indices, len(orig_indices))
        logger.info("Selection round %d/%d — order: %s", rnd + 1, num_rounds, [i + 1 for i in shuffled])
        winner_idx, reasoning_text = _run_llm_selection_round(candidate_texts, group, shuffled)
        if winner_idx is not None:
            vote_tallies[winner_idx] += 1
            round_reasonings.append({"round": rnd + 1, "order": [i + 1 for i in shuffled], "winner": winner_idx + 1, "reasoning": reasoning_text})
            logger.info("Round %d/%d voted for original candidate %d", rnd + 1, num_rounds, winner_idx + 1)
        else:
            round_reasonings.append({"round": rnd + 1, "order": [i + 1 for i in shuffled], "winner": None, "reasoning": ""})
            logger.warning("Round %d/%d returned no valid vote.", rnd + 1, num_rounds)

    print("Vote tallies:", {i + 1: v for i, v in enumerate(vote_tallies)})
    logger.info("Vote tallies: %s", {i + 1: v for i, v in enumerate(vote_tallies)})

    # ------------------------------------------------------------------
    # 3. Determine winner: most votes → structural score → lowest index
    # ------------------------------------------------------------------
    max_votes = max(vote_tallies)
    top_by_votes = [i for i, v in enumerate(vote_tallies) if v == max_votes]
    if len(top_by_votes) == 1:
        best_0idx = top_by_votes[0]
        tie_reason = "majority vote"
    else:
        # Tiebreak by structural score
        best_0idx = max(top_by_votes, key=lambda i: (structural_scores[i], -i))
        tie_reason = "structural score tiebreak after tied votes"

    best_idx = best_0idx + 1  # 1-based for display / JSON
    logger.info("Selected candidate %d via %s.", best_idx, tie_reason)
    print(f"Selected Candidate: {best_idx} (via {tie_reason})")

    # ------------------------------------------------------------------
    # 4. Save enhanced selection info
    # ------------------------------------------------------------------
    selection_info = {
        "best_candidate_index": best_idx,
        "best_candidate_path": candidates[best_0idx],
        "tie_reason": tie_reason,
        "vote_tallies": {i + 1: v for i, v in enumerate(vote_tallies)},
        "structural_scores": {i + 1: structural_scores[i] for i in range(len(structural_scores))},
        "round_details": round_reasonings,
        "candidates": candidates,
    }
    selection_path = os.path.join(args.output_dir, f"{group}_selection.json")
    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump(selection_info, f, indent=2, ensure_ascii=False)
    print(f"Saved selection info to {selection_path}")

    # Copy best candidate to authoritative path
    final_path = args.final_output_path if args.final_output_path else os.path.join(args.output_dir, f"{group}.cdt.v3.1.package.relation.pkl")
    os.makedirs(os.path.dirname(final_path) or ".", exist_ok=True)
    shutil.copy2(candidates[best_0idx], final_path)
    print(f"Copied best candidate to {final_path}")
    # Also copy CDT JSON
    best_json = candidates[best_0idx].replace(".pkl", ".json")
    final_json = final_path.replace(".pkl", ".json")
    if os.path.exists(best_json):
        shutil.copy2(best_json, final_json)
        print(f"Copied CDT JSON to {final_json}")

else:
    print("Only one candidate generated, skipping selection.")
    if candidates:
        final_path = args.final_output_path if args.final_output_path else os.path.join(args.output_dir, f"{group}.cdt.v3.1.package.relation.pkl")
        os.makedirs(os.path.dirname(final_path) or ".", exist_ok=True)
        shutil.copy2(candidates[0], final_path)
        print(f"Copied candidate to {final_path}")
        # Also copy CDT JSON
        json_src = candidates[0].replace(".pkl", ".json")
        final_json = final_path.replace(".pkl", ".json")
        if os.path.exists(json_src):
            shutil.copy2(json_src, final_json)
            print(f"Copied CDT JSON to {final_json}")
