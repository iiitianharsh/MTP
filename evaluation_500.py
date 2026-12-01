import os
import json
import time
import torch
import warnings
import string
import re
from tqdm.auto import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModel

warnings.filterwarnings("ignore")

NUM_QUERIES = 500
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BASELINE_CKPT = os.path.join(CHECKPOINT_DIR, f"baseline_{NUM_QUERIES}.json")
PROVENCE_CONTEXTS_CKPT = os.path.join(CHECKPOINT_DIR, f"provence_contexts_{NUM_QUERIES}.json")
PRUNED_EVAL_CKPT = os.path.join(CHECKPOINT_DIR, f"pruned_eval_{NUM_QUERIES}.json")
FINAL_RESULTS_JSON = f"results_{NUM_QUERIES}.json"
FINAL_RESULTS_MD = f"presentation_results_{NUM_QUERIES}.md"

# -------------------------------------------------------------
# Metric helper functions
# -------------------------------------------------------------
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_em(a_gold, a_pred):
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))

def compute_f1(a_gold, a_pred):
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    common = set(gold_toks) & set(pred_toks)
    num_same = len(common)
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def format_contexts(context_dict):
    titles = context_dict['title']
    sentences = context_dict['sentences']
    formatted = []
    for title, sents in zip(titles, sentences):
        formatted.append(f"{title}. " + "".join(sents))
    return "\n\n".join(formatted)

def extract_answer(generated_text):
    return generated_text.strip()

# -------------------------------------------------------------
# Dataset Preparation
# -------------------------------------------------------------
DATASET_CACHE_FILE = f"hotpotqa_{NUM_QUERIES}_sample.json"
if os.path.exists(DATASET_CACHE_FILE):
    print(f"Loading cached {NUM_QUERIES} questions from {DATASET_CACHE_FILE}...")
    with open(DATASET_CACHE_FILE, "r") as f:
        sample_list = json.load(f)
else:
    print(f"Downloading HotpotQA validation split and selecting {NUM_QUERIES} queries...")
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    sample = dataset.select(range(NUM_QUERIES))
    sample_list = [v for v in sample]
    with open(DATASET_CACHE_FILE, "w") as f:
        json.dump(sample_list, f)
    print(f"Saved {NUM_QUERIES} questions to {DATASET_CACHE_FILE}")

questions = [item['question'] for item in sample_list]
gold_answers = [item['answer'] for item in sample_list]
raw_contexts = [format_contexts(item['context']) for item in sample_list]

# -------------------------------------------------------------
# LLM Initialization Helper
# -------------------------------------------------------------
model_id = "Qwen/Qwen2.5-7B-Instruct"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

def load_qwen():
    print(f"Loading {model_id} in 4-bit NF4...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    return tokenizer, llm

def cleanup_model(model):
    print("Unloading model and freeing GPU memory...")
    try:
        model.cpu()
    except Exception:
        pass
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

# -------------------------------------------------------------
# Incremental Checkpointed LLM Evaluation
# -------------------------------------------------------------
def run_evaluation_with_checkpoint(tokenizer, llm, contexts, ckpt_path, stage_name="Baseline"):
    # Load existing checkpoint if available
    saved_records = {}
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r") as f:
                saved_records = json.load(f)
            print(f"[{stage_name}] Resuming from checkpoint: {len(saved_records)} / {len(questions)} queries already completed.")
        except Exception as e:
            print(f"Warning: Could not read checkpoint {ckpt_path}: {e}")
            saved_records = {}

    pbar = tqdm(range(len(questions)), desc=f"{stage_name} Eval ({len(questions)} queries)")
    
    for i in pbar:
        idx_str = str(i)
        if idx_str in saved_records:
            continue
        
        q = questions[i]
        c = contexts[i]
        a = gold_answers[i]
        
        prompt = f"Answer the question based only on the provided context.\n\nContext:\n{c}\n\nQuestion: {q}\nAnswer concisely."
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(llm.device)
        input_len = inputs.input_ids.shape[1]
        
        start_time = time.time()
        with torch.no_grad():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=32,
                pad_token_id=tokenizer.eos_token_id
            )
        end_time = time.time()
        latency = end_time - start_time
        
        gen_tokens = outputs[0][input_len:]
        output_len = len(gen_tokens)
        
        pred = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        pred = extract_answer(pred)
        
        em = compute_em(a, pred)
        f1 = compute_f1(a, pred)
        
        saved_records[idx_str] = {
            "query_idx": i,
            "question": q,
            "gold": a,
            "prediction": pred,
            "em": em,
            "f1": f1,
            "input_tokens": input_len,
            "output_tokens": output_len,
            "latency": latency
        }
        
        # Checkpoint every 10 queries
        if (i + 1) % 10 == 0 or (i + 1) == len(questions):
            with open(ckpt_path, "w") as f:
                json.dump(saved_records, f, indent=2)
                
        # Live status on progress bar
        cur_em = sum(r["em"] for r in saved_records.values()) / len(saved_records)
        cur_f1 = sum(r["f1"] for r in saved_records.values()) / len(saved_records)
        pbar.set_postfix({"EM": f"{cur_em:.3f}", "F1": f"{cur_f1:.3f}"})

    # Final save
    with open(ckpt_path, "w") as f:
        json.dump(saved_records, f, indent=2)

    total_input_tokens = sum(r["input_tokens"] for r in saved_records.values())
    total_output_tokens = sum(r["output_tokens"] for r in saved_records.values())
    total_latency = sum(r["latency"] for r in saved_records.values())
    avg_em = sum(r["em"] for r in saved_records.values()) / len(saved_records)
    avg_f1 = sum(r["f1"] for r in saved_records.values()) / len(saved_records)
    
    return {
        "em": avg_em,
        "f1": avg_f1,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "latency": total_latency,
        "records": saved_records
    }

# =============================================================
# STAGE 1: Full Context Baseline Evaluation
# =============================================================
print("\n" + "="*60)
print(f"STAGE 1: Baseline Evaluation on {NUM_QUERIES} queries")
print("="*60)

tokenizer, llm = load_qwen()
baseline_results = run_evaluation_with_checkpoint(
    tokenizer, llm, raw_contexts, BASELINE_CKPT, stage_name="Baseline"
)
print("Baseline Summary:", {k: v for k, v in baseline_results.items() if k != "records"})

cleanup_model(llm)

# =============================================================
# STAGE 2: Provence Context Pruning
# =============================================================
print("\n" + "="*60)
print(f"STAGE 2: Provence Pre-processing / Pruning on {NUM_QUERIES} queries")
print("="*60)

provence_cached = {}
if os.path.exists(PROVENCE_CONTEXTS_CKPT):
    try:
        with open(PROVENCE_CONTEXTS_CKPT, "r") as f:
            provence_cached = json.load(f)
        print(f"Found existing Provence cache with {len(provence_cached.get('pruned_contexts', []))} contexts.")
    except Exception as e:
        print(f"Warning reading Provence checkpoint: {e}")
        provence_cached = {}

if "pruned_contexts" in provence_cached and len(provence_cached["pruned_contexts"]) == len(questions):
    print("All contexts already pruned! Loading from checkpoint...")
    pruned_contexts = provence_cached["pruned_contexts"]
    provence_latency = provence_cached["latency"]
else:
    print("Loading Provence model naver/provence-reranker-debertav3-v1...")
    provence = AutoModel.from_pretrained("naver/provence-reranker-debertav3-v1", trust_remote_code=True)
    provence.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    provence.to(device)

    pruned_contexts = []
    pbar = tqdm(range(len(questions)), desc="Provence Pruning")
    start_time = time.time()
    
    for i in pbar:
        q = questions[i]
        c = raw_contexts[i]
        out = provence.process(q, c, threshold=0.1, always_select_title=True)
        pruned_contexts.append(out['pruned_context'])
        
        if (i + 1) % 25 == 0 or (i + 1) == len(questions):
            with open(PROVENCE_CONTEXTS_CKPT, "w") as f:
                json.dump({"pruned_contexts": pruned_contexts, "latency": time.time() - start_time}, f)

    end_time = time.time()
    provence_latency = end_time - start_time
    
    with open(PROVENCE_CONTEXTS_CKPT, "w") as f:
        json.dump({"pruned_contexts": pruned_contexts, "latency": provence_latency}, f, indent=2)

    cleanup_model(provence)

print(f"Provence Pruning Completed in {provence_latency:.2f} seconds.")

# =============================================================
# STAGE 3: Pruned Context Evaluation
# =============================================================
print("\n" + "="*60)
print(f"STAGE 3: Pruned Context Evaluation on {NUM_QUERIES} queries")
print("="*60)

tokenizer, llm = load_qwen()
pruned_results = run_evaluation_with_checkpoint(
    tokenizer, llm, pruned_contexts, PRUNED_EVAL_CKPT, stage_name="Provence-Pruned"
)
pruned_llm_latency = pruned_results['latency']
total_pruned_latency = pruned_llm_latency + provence_latency

print("Pruned LLM Evaluation Summary:", {k: v for k, v in pruned_results.items() if k != "records"})
print(f"Provence Latency: {provence_latency:.2f} s")
print(f"Total Pipeline Latency (Provence + LLM): {total_pruned_latency:.2f} s")

cleanup_model(llm)

# =============================================================
# STAGE 4: Final Analysis & Markdown Report Generation
# =============================================================
tokens_saved = baseline_results['input_tokens'] - pruned_results['input_tokens']
llm_time_per_token = baseline_results['latency'] / max(1, baseline_results['input_tokens'])
provence_token_cost = provence_latency / max(1e-6, llm_time_per_token)
net_savings = tokens_saved - provence_token_cost

md_content = f"""# Presentation Results: Budget-Aware Client-Side Pre-Processing for RAG ({NUM_QUERIES} Queries)

| Metric | Full Context Baseline | Provence Pruned Baseline (T=0.1) | Margin |
|--------|-----------------------|----------------------------------|--------|
| Exact Match (EM) | {baseline_results['em']:.4f} | {pruned_results['em']:.4f} | {pruned_results['em'] - baseline_results['em']:+.4f} |
| F1 Score | {baseline_results['f1']:.4f} | {pruned_results['f1']:.4f} | {pruned_results['f1'] - baseline_results['f1']:+.4f} |
| Total Input Tokens | {baseline_results['input_tokens']:,} | {pruned_results['input_tokens']:,} | Saved: {tokens_saved:,} ({(tokens_saved / max(1, baseline_results['input_tokens']) * 100):.1f}%) |
| Total Latency (s) | {baseline_results['latency']:.2f} | {total_pruned_latency:.2f} | {baseline_results['latency'] - total_pruned_latency:+.2f} s |

## Net Token Savings ({NUM_QUERIES} Queries)
- **Tokens Saved:** {tokens_saved:,} tokens
- **Baseline Input Tokens:** {baseline_results['input_tokens']:,}
- **Pruned Input Tokens:** {pruned_results['input_tokens']:,}
- **Provence Pre-processing Latency:** {provence_latency:.2f} s
- **LLM Time Per Input Token:** {llm_time_per_token * 1000:.3f} ms/token
- **Equivalent Token Cost of Latency:** ~{int(provence_token_cost):,} tokens
- **Net Effective Savings:** **{int(net_savings):,} tokens**

---
*Generated automatically by evaluation_500.py on {NUM_QUERIES} queries from HotpotQA validation distractor set.*
"""

with open(FINAL_RESULTS_MD, "w") as f:
    f.write(md_content)

final_summary_data = {
    "num_queries": NUM_QUERIES,
    "baseline": {
        "em": baseline_results['em'],
        "f1": baseline_results['f1'],
        "input_tokens": baseline_results['input_tokens'],
        "latency": baseline_results['latency']
    },
    "provence": {
        "em": pruned_results['em'],
        "f1": pruned_results['f1'],
        "input_tokens": pruned_results['input_tokens'],
        "provence_latency": provence_latency,
        "llm_latency": pruned_llm_latency,
        "total_latency": total_pruned_latency
    },
    "tokens_saved": tokens_saved,
    "provence_token_cost": provence_token_cost,
    "net_savings": net_savings
}

with open(FINAL_RESULTS_JSON, "w") as f:
    json.dump(final_summary_data, f, indent=2)

print("\n" + "="*60)
print(f"Evaluation complete for {NUM_QUERIES} queries!")
print(f"Results written to: {FINAL_RESULTS_MD} and {FINAL_RESULTS_JSON}")
print("="*60)
print(md_content)
