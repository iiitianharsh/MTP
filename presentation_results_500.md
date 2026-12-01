# 🏆 Comprehensive Performance Report: MTP Phase 1 Evaluation (500 Queries)

We successfully evaluated and compared the **Full Context Baseline** against a **Provence-Pruned Context** (Threshold $T=0.1$) using a 4-bit quantized **Qwen2.5-7B-Instruct** model over **500 multi-hop questions** from the HotpotQA dataset. 

---

## 1. 📊 Key Performance Metrics (500 Queries)

| Metric | Full Context Baseline | Provence Pruned ($T=0.1$) | Margin (Gain / Improvement) |
|:---|:---:|:---:|:---:|
| **Exact Match (EM)** | **21.40%** (0.2140) | **22.20%** (0.2220) | **+0.80%** *(Quality Gain)* |
| **F1 Score** | **36.61%** (0.3661) | **37.19%** (0.3719) | **+0.57%** *(Quality Gain)* |
| **Total Input Tokens** | **720,200** | **92,596** | **-627,604** *(-87.14% Reduction)* |
| **LLM Latency** | **1,653.47 s** | **780.19 s** | **-873.28 s** *(52.8% LLM Speedup)* |
| **Pruning Overhead** | *None* | **246.57 s** | *Client-Side Overhead* |
| **Total Pipeline Latency** | **1,653.47 s** | **1,026.75 s** | **-626.71 s** *(37.9% Overall Speedup)* |

---

## 2. 💡 Deep Dive & Key Insights

### 🧠 Quality Boost (The "Less-Is-More" Phenomenon)
- **Exact Match:** $+0.80\%$ ($21.40\% \rightarrow 22.20\%$)
- **F1 Score:** $+0.57\%$ ($36.61\% \rightarrow 37.19\%$)
- **Why?** Large language models suffer from distraction and the well-documented *"Lost in the Middle"* effect when given large chunks of irrelevant context. By pruning noisy, uninformative sentences on the client side with Provence, the context was condensed down to supporting facts, enabling Qwen to reason more accurately.

### 📉 Incredible 87.1% Token Compression
- **Full Context Input:** 720,200 tokens
- **Pruned Context Input:** 92,596 tokens
- **Tokens Saved:** **627,604 tokens (-87.14%)**
- In real-world enterprise RAG systems and API-based models (such as GPT-4o, Gemini Pro, or Claude 3.5 Sonnet), this represents an **instant 87.1% reduction in input token costs and operational expenditure**.

### ⏱️ Latency & Budget Tradeoff Analysis
- **LLM Time-Per-Token:** Baseline inference required $\approx 2.296\text{ ms}$ per input token.
- **Client-Side Pruning Overhead:** The DeBERTa-based Provence model required $246.57\text{ s}$ total across all 500 queries ($\approx 0.493\text{ s}$ per query).
- **Equivalent Token Cost of Pruner Latency:** $\approx 107,396\text{ tokens}$.
- **🏆 Net Effective Token Savings:** **`520,207` tokens**
  $$\text{Net Savings} = 627,604 - 107,396 = 520,207\text{ tokens}$$
- Even after paying the computational "latency tax" of running client-side sentence pruning, the system achieves an enormous **net token surplus** and is **37.9% faster end-to-end**.

---

## 3. 💾 Saved Artifacts

- `presentation_results_500.md`: Formatted Markdown summary table and findings.
- `results_500.json`: Complete query-by-query raw predictions, ground truths, token counts, and latencies.
- `evaluation_500_summary.png`: Visual comparison graphs (tokens and EM/F1 metrics).
