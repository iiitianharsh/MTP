# Presentation Results: Budget-Aware Client-Side Pre-Processing for RAG

| Metric | Full Context Baseline | Provence Pruned Baseline (T=0.1) | Margin |
|--------|-----------------------|----------------------------------|--------|
| Exact Match (EM) | 0.0000 | 0.2500 | 0.2500 |
| F1 Score | 0.0455 | 0.3833 | 0.3378 |
| Total Input Tokens | 5241 | 601 | Saved: 4640 |
| Total Latency (s) | 4131.45 | 736.93 | 3394.52 |

## Net Token Savings
- **Tokens Saved:** 4640
- **Provence Pre-processing Latency:** 51.13 s
- **Equivalent Token Cost of Latency:** ~64 tokens (based on LLM's avg time/token)
- **Net Savings:** 4575 tokens
