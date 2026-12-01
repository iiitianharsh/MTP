"""
Multi-Dataset RAG Evaluation & Scaling Analysis (10 Datasets)
Evaluates Budget-Aware Client-Side Pre-Processing (Provence T=0.1 + Qwen2.5-7B-Instruct 4-bit)
across 10 diverse datasets to measure Variety vs. Variation, Query-Scaling Slopes, and Failure Regimes.
"""

import argparse
import gc
import json
import os
import re
import string
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

warnings.filterwarnings("ignore")

DEFAULT_QUERIES_PER_DATASET = 100
THRESHOLD = 0.1
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
PRUNER_ID = "naver/provence-reranker-debertav3-v1"
DEFAULT_OUT_DIR = "results_10_datasets"


# -------------------------------------------------------------
# Normalization & Quality Metrics (matches evaluation_500.py)
# -------------------------------------------------------------
def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_em(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    common = set(gold_toks) & set(pred_toks)
    num_same = len(common)
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


# -------------------------------------------------------------
# 10-Dataset Registry & Uniform Adapter
# -------------------------------------------------------------
DATASET_SPECS = [
    {"name": "hotpotqa", "hf_path": "hotpotqa/hotpot_qa", "config": "distractor", "split": "validation"},
    {"name": "2wikimultihopqa", "hf_path": "framolfese/2WikiMultihopQA", "config": None, "split": "validation"},
    {"name": "musique", "hf_path": "dgslibisey/MuSiQue", "config": None, "split": "validation"},
    {"name": "squad_v2", "hf_path": "rajpurkar/squad_v2", "config": None, "split": "validation"},
    {"name": "trivia_qa", "hf_path": "mandarjoshi/trivia_qa", "config": "rc", "split": "validation"},
    {"name": "narrativeqa", "hf_path": "deepmind/narrativeqa", "config": None, "split": "validation"},
    {"name": "drop", "hf_path": "ucinlp/drop", "config": None, "split": "validation"},
    {"name": "pubmed_qa", "hf_path": "qiaojin/PubMedQA", "config": "pqa_labeled", "split": "train"},
    {"name": "ms_marco", "hf_path": "microsoft/ms_marco", "config": "v1.1", "split": "validation"},
    {"name": "boolq", "hf_path": "google/boolq", "config": None, "split": "validation"},
]


def _extract_standard_record(dataset_name: str, row: dict):
    """Normalizes heterogeneous dataset schemas into (question, answer, context)."""
    if dataset_name == "hotpotqa":
        ctx = "\n\n".join(
            f"{t}. " + "".join(s)
            for t, s in zip(row["context"]["title"], row["context"]["sentences"])
        )
        return row["question"], row["answer"], ctx

    if dataset_name in ("2wikimultihopqa", "musique"):
        if "context" in row and isinstance(row["context"], dict):
            ctx = "\n\n".join(
                f"{t}. " + "".join(s)
                for t, s in zip(row["context"]["title"], row["context"]["sentences"])
            )
        elif "paragraphs" in row:
            ctx = "\n\n".join(
                f"{p.get('title', 'Doc')}. {p.get('paragraph_text', '')}"
                for p in row["paragraphs"]
            )
        else:
            ctx = str(row.get("context", ""))
        return row["question"], row["answer"], ctx

    if dataset_name == "squad_v2":
        ans = row["answers"]["text"][0] if row["answers"]["text"] else "unanswerable"
        return row["question"], ans, f"{row.get('title', 'Context')}. {row['context']}"

    if dataset_name == "trivia_qa":
        ans = row["answer"]["value"]
        pages = row.get("entity_pages", {}).get("wiki_context", [])
        ctx = "\n\n".join(pages[:3]) if pages else str(row.get("search_results", {}).get("search_context", [""])[:3])
        return row["question"], ans, ctx[:8000]

    if dataset_name == "narrativeqa":
        q = row["question"]["text"]
        ans = row["answers"][0]["text"]
        ctx = row["document"].get("summary", {}).get("text", "") or row["document"].get("text", "")[:8000]
        return q, ans, ctx

    if dataset_name == "drop":
        spans = row.get("answers_spans", {}).get("spans", [])
        ans = spans[0] if spans else ""
        return row["question"], ans, row["passage"]

    if dataset_name == "pubmed_qa":
        ctx = "\n\n".join(row["context"]["contexts"])
        return row["question"], row["final_decision"], ctx

    if dataset_name == "ms_marco":
        passages = row.get("passages", {}).get("passage_text", [])
        ans = row["answers"][0] if row.get("answers") else ""
        return row["query"], ans, "\n\n".join(passages)

    if dataset_name == "boolq":
        ans = "yes" if row["answer"] else "no"
        return row["question"], ans, f"{row.get('title', 'Passage')}. {row['passage']}"

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_normalized_dataset(spec: dict, limit: int, ckpt_dir: str) -> list:
    cache_file = os.path.join(ckpt_dir, f"data_{spec['name']}_{limit}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            return json.load(f)

    kwargs = {"split": spec["split"], "streaming": True}
    if spec["config"]:
        ds = load_dataset(spec["hf_path"], spec["config"], **kwargs)
    else:
        ds = load_dataset(spec["hf_path"], **kwargs)

    records = []
    for row in ds:
        q, a, c = _extract_standard_record(spec["name"], row)
        if q and a and c.strip():
            records.append({"question": q, "answer": a, "context": c})
        if len(records) >= limit:
            break

    with open(cache_file, "w") as f:
        json.dump(records, f, indent=2)
    return records


# -------------------------------------------------------------
# Model Helpers
# -------------------------------------------------------------
def load_qwen(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    if torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        llm = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_config, device_map="auto"
        )
    else:
        llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
        llm.eval()
    return tokenizer, llm


def cleanup_model(model):
    try:
        model.cpu()
    except Exception:
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_llm_stage(tokenizer, llm, questions, contexts, golds, ckpt_path, desc):
    records = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            records = json.load(f)

    for i in tqdm(range(len(questions)), desc=desc):
        key = str(i)
        if key in records:
            continue

        prompt = (
            f"Answer the question based only on the provided context.\n\n"
            f"Context:\n{contexts[i]}\n\nQuestion: {questions[i]}\nAnswer concisely."
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(llm.device)
        in_len = inputs.input_ids.shape[1]

        t0 = time.time()
        with torch.no_grad():
            out = llm.generate(
                **inputs, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        latency = time.time() - t0

        pred = tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()
        records[key] = {
            "query_idx": i,
            "question": questions[i],
            "gold": golds[i],
            "prediction": pred,
            "em": compute_em(golds[i], pred),
            "f1": compute_f1(golds[i], pred),
            "input_tokens": in_len,
            "latency": latency,
        }
        if (i + 1) % 10 == 0 or (i + 1) == len(questions):
            with open(ckpt_path, "w") as f:
                json.dump(records, f, indent=2)

    return [records[str(i)] for i in range(len(questions))]


def run_provence_stage(provence, questions, raw_contexts, ckpt_path, desc="Provence Pruning"):
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            cached = json.load(f)
        if len(cached.get("pruned_contexts", [])) == len(questions):
            return cached["pruned_contexts"], cached["per_query_latency"]

    pruned_contexts = []
    per_query_latency = []
    for i in tqdm(range(len(questions)), desc=desc):
        t0 = time.time()
        out = provence.process(questions[i], raw_contexts[i], threshold=THRESHOLD, always_select_title=True)
        per_query_latency.append(time.time() - t0)
        pruned_contexts.append(out["pruned_context"])

    with open(ckpt_path, "w") as f:
        json.dump({"pruned_contexts": pruned_contexts, "per_query_latency": per_query_latency}, f)

    return pruned_contexts, per_query_latency


# -------------------------------------------------------------
# Main Evaluation + Variety vs Variation + Plotting
# -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries-per-dataset", type=int, default=DEFAULT_QUERIES_PER_DATASET)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir = args.out_dir
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    datasets_data = {}
    for spec in DATASET_SPECS:
        try:
            datasets_data[spec["name"]] = load_normalized_dataset(
                spec, args.queries_per_dataset, ckpt_dir
            )
            print(f"Loaded {spec['name']}: {len(datasets_data[spec['name']])} queries")
        except Exception as exc:
            print(f"Skipping {spec['name']} due to load error: {exc}")

    # Stage 1: Load Provence once and prune all datasets
    pruned_by_ds = {}
    need_pruning = any(
        not os.path.exists(os.path.join(ckpt_dir, f"provence_{name}.json"))
        for name in datasets_data
    )
    provence = None
    if need_pruning:
        provence = AutoModel.from_pretrained(PRUNER_ID, trust_remote_code=True)
        provence.eval()
        provence.to("cuda" if torch.cuda.is_available() else "cpu")

    for name, rows in datasets_data.items():
        qs = [r["question"] for r in rows]
        cs = [r["context"] for r in rows]
        pruned_by_ds[name] = run_provence_stage(
            provence, qs, cs, os.path.join(ckpt_dir, f"provence_{name}.json"), f"Provence [{name}]"
        )

    if provence is not None:
        cleanup_model(provence)

    # Stage 2: Load Qwen once for Baseline & Pruned across all datasets
    tokenizer, llm = load_qwen(args.model_id)
    summary = {}
    failure_cases = []

    for name, rows in datasets_data.items():
        qs = [r["question"] for r in rows]
        golds = [r["answer"] for r in rows]
        raw_cs = [r["context"] for r in rows]
        pruned_cs, prune_lats = pruned_by_ds[name]

        base_recs = run_llm_stage(
            tokenizer, llm, qs, raw_cs, golds,
            os.path.join(ckpt_dir, f"base_{name}.json"), f"Baseline [{name}]"
        )
        pruned_recs = run_llm_stage(
            tokenizer, llm, qs, pruned_cs, golds,
            os.path.join(ckpt_dir, f"pruned_{name}.json"), f"Pruned [{name}]"
        )

        base_toks = np.array([r["input_tokens"] for r in base_recs])
        pruned_toks = np.array([r["input_tokens"] for r in pruned_recs])
        base_lat = sum(r["latency"] for r in base_recs)
        pruned_llm_lat = sum(r["latency"] for r in pruned_recs)
        prune_lat_total = sum(prune_lats)
        llm_time_per_tok = base_lat / max(1, int(base_toks.sum()))
        equiv_prune_cost = prune_lat_total / max(1e-9, llm_time_per_tok)
        tokens_saved = int(base_toks.sum() - pruned_toks.sum())
        net_savings = tokens_saved - equiv_prune_cost

        q_axis = np.arange(1, len(rows) + 1)
        cum_base = np.cumsum(base_toks)
        cum_pruned = np.cumsum(pruned_toks)
        slope_base = float(np.polyfit(q_axis, cum_base, 1)[0])
        slope_pruned = float(np.polyfit(q_axis, cum_pruned, 1)[0])

        # Collect explicit failure cases
        for i, (b, p, p_lat) in enumerate(zip(base_recs, pruned_recs, prune_lats)):
            q_saved = b["input_tokens"] - p["input_tokens"]
            q_cost = p_lat / max(1e-9, llm_time_per_tok)
            if (b["em"] == 1 and p["em"] == 0) or (q_saved - q_cost < 0):
                failure_cases.append({
                    "dataset": name,
                    "query_idx": i,
                    "question": b["question"],
                    "baseline_em": b["em"],
                    "pruned_em": p["em"],
                    "baseline_tokens": b["input_tokens"],
                    "pruned_tokens": p["input_tokens"],
                    "tokens_saved": q_saved,
                    "net_savings_query": q_saved - q_cost,
                    "failure_type": (
                        "accuracy_regression" if (b["em"] == 1 and p["em"] == 0)
                        else "negative_net_savings_crossover"
                    ),
                })

        summary[name] = {
            "n_queries": len(rows),
            "baseline_em": float(np.mean([r["em"] for r in base_recs])),
            "pruned_em": float(np.mean([r["em"] for r in pruned_recs])),
            "baseline_f1": float(np.mean([r["f1"] for r in base_recs])),
            "pruned_f1": float(np.mean([r["f1"] for r in pruned_recs])),
            "baseline_tokens": int(base_toks.sum()),
            "pruned_tokens": int(pruned_toks.sum()),
            "mean_base_tokens": float(base_toks.mean()),
            "mean_pruned_tokens": float(pruned_toks.mean()),
            "compression_pct": float(tokens_saved / max(1, int(base_toks.sum())) * 100),
            "baseline_latency": float(base_lat),
            "pruned_llm_latency": float(pruned_llm_lat),
            "prune_latency": float(prune_lat_total),
            "equiv_prune_cost": float(equiv_prune_cost),
            "net_savings": float(net_savings),
            "slope_baseline": slope_base,
            "slope_pruned": slope_pruned,
            "cum_baseline": cum_base.tolist(),
            "cum_pruned": cum_pruned.tolist(),
        }

    cleanup_model(llm)

    # Cross-dataset Variety vs Variation Aggregation
    ds_names = list(summary.keys())
    min_n = min(summary[n]["n_queries"] for n in ds_names)
    base_mat = np.array([summary[n]["cum_baseline"][:min_n] for n in ds_names])
    pruned_mat = np.array([summary[n]["cum_pruned"][:min_n] for n in ds_names])
    q_axis = np.arange(1, min_n + 1)

    mean_base, std_base = base_mat.mean(axis=0), base_mat.std(axis=0)
    mean_pruned, std_pruned = pruned_mat.mean(axis=0), pruned_mat.std(axis=0)

    # Plot 1: Tokens vs. Number of Queries
    plt.figure(figsize=(10, 5.5))
    for n in ds_names:
        plt.plot(q_axis, summary[n]["cum_baseline"][:min_n], color="#6366F1", alpha=0.22, linewidth=1)
        plt.plot(q_axis, summary[n]["cum_pruned"][:min_n], color="#10B981", alpha=0.22, linewidth=1)

    plt.plot(q_axis, mean_base, color="#4338CA", linewidth=2.8, label="10-Dataset Mean: Full Context Baseline")
    plt.fill_between(q_axis, np.maximum(0, mean_base - std_base), mean_base + std_base, color="#6366F1", alpha=0.14)
    plt.plot(q_axis, mean_pruned, color="#047857", linewidth=2.8, label="10-Dataset Mean: Provence Pruned (T=0.1)")
    plt.fill_between(q_axis, np.maximum(0, mean_pruned - std_pruned), mean_pruned + std_pruned, color="#10B981", alpha=0.14)

    plt.title(f"Tokens vs. Number of Queries Across {len(ds_names)} Datasets (Mean ± 1σ Variation)")
    plt.xlabel("Number of Queries (Q)")
    plt.ylabel("Cumulative Input Tokens")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "tokens_vs_queries_10datasets.png"), dpi=300)
    plt.close()

    # Plot 2: Variety vs Variation per dataset
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(ds_names))
    w = 0.36
    ax1.bar(x - w/2, [summary[n]["mean_base_tokens"] for n in ds_names], w, label="Baseline", color="#4F46E5")
    ax1.bar(x + w/2, [summary[n]["mean_pruned_tokens"] for n in ds_names], w, label="Pruned (T=0.1)", color="#10B981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_names, rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Mean Input Tokens / Query")
    ax1.set_title("Load Variety: Tokens/Query Across 10 Datasets")
    ax1.legend()

    ax2.bar(x - w/2, [summary[n]["baseline_f1"] for n in ds_names], w, label="Baseline F1", color="#4F46E5")
    ax2.bar(x + w/2, [summary[n]["pruned_f1"] for n in ds_names], w, label="Pruned F1", color="#10B981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_names, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("F1 Score")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Quality Across 10 Datasets (Baseline vs. Pruned F1)")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "variety_vs_variation_10datasets.png"), dpi=300)
    plt.close()

    # Markdown Summary Report
    grand = {
        "base_em": float(np.mean([summary[n]["baseline_em"] for n in ds_names])),
        "prune_em": float(np.mean([summary[n]["pruned_em"] for n in ds_names])),
        "base_f1": float(np.mean([summary[n]["baseline_f1"] for n in ds_names])),
        "prune_f1": float(np.mean([summary[n]["pruned_f1"] for n in ds_names])),
        "comp": float(np.mean([summary[n]["compression_pct"] for n in ds_names])),
        "comp_std": float(np.std([summary[n]["compression_pct"] for n in ds_names])),
        "slope_base": float(np.mean([summary[n]["slope_baseline"] for n in ds_names])),
        "slope_prune": float(np.mean([summary[n]["slope_pruned"] for n in ds_names])),
        "net_savings_mean": float(np.mean([summary[n]["net_savings"] for n in ds_names])),
        "net_savings_total": float(np.sum([summary[n]["net_savings"] for n in ds_names])),
    }

    lines = [
        f"# 10-Dataset Benchmark Report (`{args.model_id}`, {args.queries_per_dataset} queries/dataset)\n",
        "| Dataset | Base Tokens | Pruned Tokens | Compression | Base EM / F1 | Pruned EM / F1 | Slope (Base -> Pruned) | Net Savings (tok) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in ds_names:
        s = summary[n]
        lines.append(
            f"| {n} | {s['baseline_tokens']:,} | {s['pruned_tokens']:,} | {s['compression_pct']:.1f}% | "
            f"{s['baseline_em']:.2f} / {s['baseline_f1']:.2f} | {s['pruned_em']:.2f} / {s['pruned_f1']:.2f} | "
            f"{s['slope_baseline']:.1f} -> {s['slope_pruned']:.1f} | {s['net_savings']:+.0f} |"
        )
    lines.append(
        f"| **10-Dataset Mean (±σ)** | — | — | **{grand['comp']:.1f}% (±{grand['comp_std']:.1f}%)** | "
        f"**{grand['base_em']:.3f} / {grand['base_f1']:.3f}** | **{grand['prune_em']:.3f} / {grand['prune_f1']:.3f}** | "
        f"**{grand['slope_base']:.1f} -> {grand['slope_prune']:.1f}** | **Mean {grand['net_savings_mean']:+.0f} (Total {grand['net_savings_total']:+.0f})** |"
    )
    lines.append(f"\nTotal failure cases flagged: **{len(failure_cases)}**")

    with open(os.path.join(out_dir, "summary_10datasets.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "summary_10datasets.json"), "w") as f:
        json.dump({"model_id": args.model_id, "grand_mean": grand, "datasets": summary}, f, indent=2)
    with open(os.path.join(out_dir, "failure_analysis_10datasets.json"), "w") as f:
        json.dump(failure_cases, f, indent=2)

    print("\n".join(lines))
    print(f"\nSaved artifacts under {out_dir}/")


if __name__ == "__main__":
    main()
