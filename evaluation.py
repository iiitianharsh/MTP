import json
import time
import torch
import warnings
import string
import re
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModel

warnings.filterwarnings("ignore")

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

print("Formatting HotpotQA sample...")
dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
sample = dataset.select(range(4))

sample_list = [v for v in sample]
with open("hotpotqa_sample.json", "w") as f:
    json.dump(sample_list, f)
print("Saved 100 questions to hotpotqa_sample.json")

def format_contexts(context_dict):
    titles = context_dict['title']
    sentences = context_dict['sentences']
    formatted = []
    for title, sents in zip(titles, sentences):
        formatted.append(f"{title}. " + "".join(sents))
    return "\n\n".join(formatted)

def extract_answer(generated_text):
    return generated_text.strip()

questions = [item['question'] for item in sample_list]
gold_answers = [item['answer'] for item in sample_list]
raw_contexts = [format_contexts(item['context']) for item in sample_list]

print("Initializing Qwen in 4-bit...")
model_id = "Qwen/Qwen2.5-7B-Instruct"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

llm = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

def run_evaluation(pruned_contexts, use_provence=False):
    total_input_tokens = 0
    total_output_tokens = 0
    total_latency = 0.0
    em_scores = []
    f1_scores = []
    
    for i in range(len(questions)):
        q = questions[i]
        c = pruned_contexts[i]
        a = gold_answers[i]
        
        prompt = f"Answer the question based only on the provided context.\n\nContext:\n{c}\n\nQuestion: {q}\nAnswer concisely."
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(llm.device)
        input_len = inputs.input_ids.shape[1]
        total_input_tokens += input_len
        
        start_time = time.time()
        with torch.no_grad():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=32,
                pad_token_id=tokenizer.eos_token_id
            )
        end_time = time.time()
        
        latency = end_time - start_time
        total_latency += latency
        
        gen_tokens = outputs[0][input_len:]
        total_output_tokens += len(gen_tokens)
        
        pred = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        pred = extract_answer(pred)
        
        em_scores.append(compute_em(a, pred))
        f1_scores.append(compute_f1(a, pred))
        
    return {
        "em": sum(em_scores) / len(em_scores),
        "f1": sum(f1_scores) / len(f1_scores),
        "input_tokens": total_input_tokens,
        "latency": total_latency
    }

print("Running Baseline Evaluation...")
baseline_results = run_evaluation(raw_contexts)

print("Baseline Results:", baseline_results)
llm.cpu()
del llm
import gc
gc.collect()
torch.cuda.empty_cache()

print("Initializing Provence...")
provence = AutoModel.from_pretrained("naver/provence-reranker-debertav3-v1", trust_remote_code=True)
provence.eval()
provence.to("cuda" if torch.cuda.is_available() else "cpu")

pruned_contexts = []
provence_latency = 0.0

print("Running Provence pre-processing...")
start_time = time.time()
for i in range(len(questions)):
    q = questions[i]
    c = raw_contexts[i]
    out = provence.process(q, c, threshold=0.1, always_select_title=True)
    pruned_contexts.append(out['pruned_context'])

end_time = time.time()
provence_latency = end_time - start_time
provence.cpu()
del provence
gc.collect()
torch.cuda.empty_cache()

print("Re-initializing Qwen for Pruned Evaluation...")
llm = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)
print("Running Pruned Evaluation...")
pruned_results = run_evaluation(pruned_contexts, use_provence=True)
pruned_results['latency'] += provence_latency

print("Pruned Results:", pruned_results)
print(f"Provence Latency: {provence_latency:.2f} s")

tokens_saved = baseline_results['input_tokens'] - pruned_results['input_tokens']
llm_time_per_token = baseline_results['latency'] / baseline_results['input_tokens']
provence_token_cost = provence_latency / llm_time_per_token
net_savings = tokens_saved - provence_token_cost

md_content = f"""# Presentation Results: Budget-Aware Client-Side Pre-Processing for RAG

| Metric | Full Context Baseline | Provence Pruned Baseline (T=0.1) | Margin |
|--------|-----------------------|----------------------------------|--------|
| Exact Match (EM) | {baseline_results['em']:.4f} | {pruned_results['em']:.4f} | {pruned_results['em'] - baseline_results['em']:.4f} |
| F1 Score | {baseline_results['f1']:.4f} | {pruned_results['f1']:.4f} | {pruned_results['f1'] - baseline_results['f1']:.4f} |
| Total Input Tokens | {baseline_results['input_tokens']} | {pruned_results['input_tokens']} | Saved: {tokens_saved} |
| Total Latency (s) | {baseline_results['latency']:.2f} | {pruned_results['latency']:.2f} | {baseline_results['latency'] - pruned_results['latency']:.2f} |

## Net Token Savings
- **Tokens Saved:** {tokens_saved}
- **Provence Pre-processing Latency:** {provence_latency:.2f} s
- **Equivalent Token Cost of Latency:** ~{int(provence_token_cost)} tokens (based on LLM's avg time/token)
- **Net Savings:** {int(net_savings)} tokens
"""

with open("presentation_results.md", "w") as f:
    f.write(md_content)

print("Evaluation complete. Results written to presentation_results.md.")
