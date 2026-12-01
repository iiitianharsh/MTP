# MTP Project Specification: Budget-Aware Client-Side Context Pre-Processing for RAG

## 1. Final Deliverable & Core Objective

The end deliverable of this MTP project is an **empirically validated, budget-aware client-side RAG pre-processing pipeline** together with a **multi-dataset scaling and failure analysis** proving:

1. **Whether input tokens were reduced** without degrading downstream LLM answer quality (Exact Match and F1).
2. **Whether net savings remain positive** after accounting for the computational latency ("latency tax") of client-side pruning.
3. **How the system generalizes across load variety vs. load variation** when evaluated on **10 diverse datasets** (averaged across all 10 for precision) rather than a single benchmark.
4. **How cumulative tokens scale with query volume** ($Q$ vs. Tokens comparison graph, slope analysis, and identification of real-world fit vs. failure regimes).

### Phase 1 Verified Baseline (Single-Dataset: HotpotQA, 500 Queries)
From [`presentation_results_500.md`](presentation_results_500.md) (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 + `naver/provence-reranker-debertav3-v1` at threshold $T = 0.1$):

| Metric | Full Context Baseline | Provence Pruned ($T = 0.1$) | Margin / Improvement |
| :--- | :---: | :---: | :---: |
| **Exact Match (EM)** | 21.40% (`0.2140`) | 22.20% (`0.2220`) | **+0.80%** |
| **F1 Score** | 36.61% (`0.3661`) | 37.19% (`0.3719`) | **+0.57%** |
| **Total Input Tokens** | 720,200 | 92,596 | **-627,604 (-87.14%)** |
| **Mean Tokens / Query** | 1,440.40 | 185.19 | **-1,255.21 (-87.14%)** |
| **LLM Latency** | 1,653.47 s | 780.19 s | **-873.28 s (-52.8%)** |
| **Client-Side Pruning Overhead** | None | 246.57 s | `0.493 s/query` overhead |
| **Total Pipeline Latency** | 1,653.47 s | 1,026.75 s | **-626.71 s (-37.9%)** |
| **Equivalent Token Cost of Latency** | — | ~107,396 tokens | Based on `2.296 ms/token` |
| **Net Effective Token Savings** | — | **520,207 tokens** | `627,604 - 107,396` |

---

## 2. Work Packages (WPs)

| WP | Name | Objective & Deliverables | Key Scripts / Artifacts |
| :--- | :--- | :--- | :--- |
| **WP1** | **Client-Side Pruning & Inference Pipeline** | Build checkpointed, VRAM-safe evaluation pipeline pairing DeBERTa-based sentence pruning (`Provence`) with quantized LLM inference (`Qwen2.5-7B-Instruct` 4-bit NF4). | `evaluation_500.py`, `evaluation_500.ipynb` |
| **WP2** | **Evaluation Metrics & Budget Accounting** | Standardize quality metrics (EM, F1), token compression metrics, latency-to-token conversion, and Net Effective Token Savings. | `presentation_results_500.md`, `results_500.json` |
| **WP3** | **Variety vs. Variation Benchmark (10 Datasets)** | Expand from single-dataset validation (HotpotQA) to 10 diverse datasets; compute per-dataset scores, cross-dataset grand mean ($\mu_{10}$), and variance ($\sigma_{10}$). | `evaluate_10_datasets.py` |
| **WP4** | **Query-Scaling & Slope Analysis** | Plot Cumulative Tokens ($y$) vs. Number of Queries ($x$) for Baseline vs. Pruned across datasets, extract slopes ($\Delta \text{Tokens}/\Delta Q$), and explain curve behavior. | `evaluate_10_datasets.py` (graph & JSON export) |
| **WP5** | **Real-World Fit & Failure-Mode Investigation** | Contrast real-world enterprise RAG workloads against failure regimes (bridge-hop pruning loss, short-context latency crossover, high-density synthesis). | Failure-case log & Section 6 below |

---

## 3. Token Reduction Methodology & Evaluation Metrics

### Methodology
1. **Context Formatting:** Retrieved passages are formatted as `"{title}. {sentences}"` separated by blank lines.
2. **Client-Side Sentence Pruning (Provence):** `naver/provence-reranker-debertav3-v1` scores each sentence against the query $q$ and removes sentences scoring below threshold $T = 0.1$ while preserving document titles (`always_select_title=True`).
3. **LLM Answer Generation:** Both raw and pruned contexts are fed into `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 via BitsAndBytes, `max_new_tokens=32`).

### Evaluation Metrics
- **Exact Match (EM) & Token F1:** Computed after standard SQuAD/HotpotQA normalization (lowercasing, removing articles `a/an/the`, stripping punctuation, collapsing whitespace).
- **Compression Ratio:**
  $$\text{Compression} = 1 - \frac{T_{\text{pruned}}}{T_{\text{baseline}}}$$
- **Net Effective Token Savings (Budget-Aware Metric):**
  $$\tau_{\text{LLM}} = \frac{\text{Latency}_{\text{baseline}}}{T_{\text{baseline}}}, \qquad C_{\text{prune}} = \frac{\text{Latency}_{\text{prune}}}{\tau_{\text{LLM}}}, \qquad \text{Net Savings} = (T_{\text{baseline}} - T_{\text{pruned}}) - C_{\text{prune}}$$
- **Query-Scaling Slope ($m$):** Linear rate of cumulative token growth per query:
  $$m = \frac{d T(Q)}{dQ} \approx \bar{t} \quad (\text{tokens / query})$$
- **Cross-Dataset Precision Metrics (10 Datasets):** Grand mean $\mu_{10} = \frac{1}{10}\sum_{d=1}^{10} M_d$ and standard deviation $\sigma_{10}$ across all 10 datasets for EM, F1, Compression %, Net Savings, and Slope $m$.

---

## 4. Testing Framework: Variety vs. Variation of Load (10 Datasets)

Testing on a single dataset only captures **within-dataset variation** (query-to-query fluctuation under one fixed retrieval structure and domain). Testing on **10 distinct datasets** and averaging across all 10 introduces **load variety**, increasing statistical precision and exposing where pruning helps or breaks.

| Dimension | Single-Dataset Testing (Variation Only) | 10-Dataset Suite (Variety + Variation) |
| :--- | :--- | :--- |
| **Load Characteristic** | Homogeneous distractor count (~10 Wikipedia paragraphs) and uniform multi-hop style. | Heterogeneous domain vocabulary, context lengths (short abstracts to long narratives), hop depths (1–4 hops), and unanswerable queries. |
| **Precision & Bias** | High risk of overfitting threshold $T=0.1$ to HotpotQA's distractor ratio. | Averaging across 10 datasets reduces domain bias ($\text{SE} \propto \sigma / \sqrt{10}$) and reveals variance across load types. |
| **Graph Output** | Single pair of curves (Baseline vs. Pruned). | 10 per-dataset curves + **10-dataset mean curve ($\pm 1\sigma$ variation band)** for both Baseline and Pruned. |

### 10-Dataset Evaluation Suite
1. **HotpotQA (`hotpotqa/hotpot_qa`, `distractor`)** — Multi-hop Wikipedia QA with 8 distractor + 2 gold paragraphs *(Phase 1 completed: 500 queries)*.
2. **2WikiMultiHopQA** — Compositional, comparison, and inference multi-hop QA.
3. **MuSiQue** — 2-to-4-hop sequential multi-hop reasoning (high bridge-sentence sensitivity).
4. **SQuAD v2 (`rajpurkar/squad_v2`)** — Short single-paragraph extractive QA including unanswerable questions (tests short-context overhead).
5. **TriviaQA (`mandarjoshi/trivia_qa`, `rc`)** — Open-domain factoid QA with noisy retrieved evidence.
6. **NarrativeQA (`deepmind/narrativeqa`)** — Long-context comprehension over stories/scripts.
7. **DROP (`ucinlp/drop`)** — Discrete numerical & reading-comprehension QA over paragraphs.
8. **PubMedQA (`qiaojin/PubMedQA`, `pqa_labeled`)** — Biomedical abstract reasoning (`yes/no/maybe` + long context).
9. **MS MARCO (`microsoft/ms_marco`, `v1.1`)** — Real-world web search passage RAG.
10. **BoolQ (`google/boolq`)** — Natural yes/no Wikipedia passage comprehension.

---

## 5. Query-Scaling Graph ($Q$ vs. Tokens) & Slope Analysis

- **X-axis:** Number of Queries ($Q = 1, 2, \dots, N$).
- **Y-axis:** Cumulative Input Tokens $T(Q) = \sum_{i=1}^{Q} t_i$ (comparing **Full Context Baseline** vs. **Provence Pruned $T=0.1$**).

### Why the Pruned Graph Behaves With a Low Slope
1. **Distractor-Invariant Core Extraction:** In typical RAG pipelines, top-$k$ retrieval fetches ~1,200–2,000 tokens per query, of which only 10–15% of sentences contain supporting facts. Because Provence filters out non-supporting sentences below $T=0.1$, the retained context stays tightly bounded (~130–250 tokens) even as raw retrieval size fluctuates.
2. **Constant Prompt Floor:** Every pruned query retains a fixed instruction header (~45 tokens for the system/user prompt template and question) plus document titles (`always_select_title=True`). This defines the minimum possible slope ($m_{\min} \approx 60\text{–}90\text{ tokens/query}$).
3. **Linearly Compounding Divergence:** In Phase 1 (HotpotQA, 500 queries), the baseline slope is **$m_{\text{base}} = 1,440.40$ tokens/query**, whereas the pruned slope is **$m_{\text{prune}} = 185.19$ tokens/query** — a **7.78× flatter slope**. Every additional query adds `1,255.21` fewer input tokens, causing cumulative savings to diverge linearly with $Q$.
4. **Cross-Dataset Variation Band:** Across 10 datasets, datasets with long noisy contexts (HotpotQA, TriviaQA, NarrativeQA) produce the widest gap between $m_{\text{base}}$ and $m_{\text{prune}}$, whereas already-short single-paragraph datasets (SQuAD v2, PubMedQA) produce a narrower gap and slightly higher variance in compression ratio.

---

## 6. Real-World Applicability & Failure-Mode Analysis

### Where the Mechanism Fits Real-World RAG (Better Than Baseline)
- **High-Noise Enterprise / Multi-Doc RAG:** When vector search returns top-10 to top-20 chunks, pruning removes 80–90% of irrelevant text client-side before paying API token fees or hitting LLM context bottlenecks.
- **API Cost & TTFT Reduction:** On metered commercial APIs (OpenAI, Gemini, Anthropic), an 87% input token reduction directly cuts per-query API spend and speeds up prefill latency.
- **Quality Preservation / Gain:** Eliminating distractor sentences mitigates the *"Lost in the Middle"* effect (`+0.80% EM`, `+0.57% F1` observed on 500 HotpotQA queries).

### Where the Mechanism Fails (Graph Inflections & Degradation Regimes)
1. **Short-Context Latency Crossover (Net Savings $< 0$):**
   - On Phase 1 hardware, client-side Provence pruning costs `0.493 s/query`, equivalent to `~214.8` LLM tokens/query (`246.57 s / 500 / 0.002296 s/token`).
   - Whenever a dataset's raw context is short enough that `tokens_saved < ~215 tokens/query` (e.g., SQuAD v2 or short PubMedQA abstracts), **Net Effective Token Savings turns negative** — pruning spends more compute time than it saves at the LLM.
2. **Multi-Hop Bridge Pruning Failure (EM/F1 Drop):**
   - On 3–4 hop questions (MuSiQue, 2WikiMultiHopQA), Hop 2's supporting sentence may not lexically or semantically match the initial question until Hop 1 is answered. Single-pass Provence pruning can drop the bridge sentence below $T=0.1$, causing **silent accuracy collapse** despite high token savings.
3. **High-Density / Aggregation Queries (Slope Convergence):**
   - For summarization, comparison, or "list all entities" queries where most sentences are relevant, Provence keeps nearly all sentences. On the $Q$ vs. Tokens graph, $m_{\text{pruned}} \to m_{\text{baseline}}$ while still incurring DeBERTa overhead.
4. **Static Threshold Fragility ($T = 0.1$):**
   - A single static threshold cannot adapt to both sparse web passages (TriviaQA) and dense technical/numerical passages (DROP, PubMedQA). Dense domains risk over-pruning subtle evidence; verbose domains risk under-pruning.
5. **Coreference Fragmentation & 512-Token Chunking Window (`modeling_provence.py`):**
   - Independent sentence scoring can retain a target sentence containing an unresolved pronoun (e.g., *"It was founded in 1998"*) while dropping the preceding sentence defining *"He"*, degrading LLM answer accuracy. Additionally, `naver/provence-reranker-debertav3-v1` enforces a `512`-token maximum context window, splitting longer contexts into independent chunks and potentially degrading pruning quality across chunk boundaries.

---

## 7. Phase 2 Measured 10-Dataset Benchmark (Local CPU Validation Run)

Executed [`evaluate_10_datasets.py`](evaluate_10_datasets.py) across all **10 datasets** (`5` queries per dataset = `50` total queries) using `naver/provence-reranker-debertav3-v1` ($T = 0.1$) and `Qwen/Qwen2.5-0.5B-Instruct` on CPU (since local hardware has no CUDA GPU for 4-bit 7B inference). Full outputs are saved in:
- [`results_10_datasets/summary_10datasets.md`](results_10_datasets/summary_10datasets.md)
- [`results_10_datasets/summary_10datasets.json`](results_10_datasets/summary_10datasets.json)
- [`results_10_datasets/failure_analysis_10datasets.json`](results_10_datasets/failure_analysis_10datasets.json)
- [`results_10_datasets/tokens_vs_queries_10datasets.png`](results_10_datasets/tokens_vs_queries_10datasets.png)
- [`results_10_datasets/variety_vs_variation_10datasets.png`](results_10_datasets/variety_vs_variation_10datasets.png)

### Key Measured 10-Dataset Averages & Empirical Findings
- **10-Dataset Mean Compression:** **`70.0% (±16.4%)`** (range: `48.4%` on `pubmed_qa` to `95.5%` on `musique`).
- **10-Dataset Mean Query-Scaling Slope:** **`867.0` $\rightarrow$ `170.5` tokens/query** (**`5.08×` flatter slope**).
- **10-Dataset Mean Quality:** EM **`0.100` $\rightarrow$ `0.140`** (`+4.0%`), F1 **`0.200` $\rightarrow$ `0.265`** (`+0.066`), led by `trivia_qa` (`F1: 0.12 -> 0.50`, `EM: 0.00 -> 0.40`), `narrativeqa` (`F1: 0.32 -> 0.57`), and `hotpotqa` (`F1: 0.23 -> 0.35`).
- **Empirical Failure Modes Observed:**
  1. **CPU Pruning Latency Crossover (`26` flagged queries):** Because Provence splits contexts `>512` tokens on CPU, multi-chunk datasets (`hotpotqa`, `2wikimultihopqa`, `musique`, `trivia_qa`, `ms_marco`) incurred `43 s`–`106 s` of CPU pruning time against a fast 0.5B model, yielding negative Net Savings (`-1,029` to `-3,255` tokens) on CPU, whereas 1-chunk datasets (`squad_v2`, `narrativeqa`, `drop`, `pubmed_qa`, `boolq`) stayed Net-Positive (`+113` to `+388` tokens). On Colab GPU (Phase 1), Provence took only `0.493 s/query`, yielding `+520,207` Net Savings against 7B inference.
  2. **Numerical / Biomedical F1 Regression:** `drop` F1 fell `0.122 -> 0.000` (numerical reasoning context pruned) and `pubmed_qa` F1 edged down `0.117 -> 0.107`.
  3. **Multi-Hop Over-Pruning:** `musique` compressed `95.5%` (`11,162 -> 498` tokens), stripping bridge evidence (`0.00` EM/F1).

---

## 8. Complete 5-Dataset Overall Average, Zoomed Graph & Real-World Case Studies

To avoid flat-line compression of the pruned curve on full-scale plots and provide an averaged cross-domain evaluation across **5 distinct RAG load varieties**, [`results_10_datasets/summary_5datasets_overall.md`](results_10_datasets/summary_5datasets_overall.md) and [`results_10_datasets/variety_variation_5datasets_zoomed.png`](results_10_datasets/variety_variation_5datasets_zoomed.png) aggregate:
- `hotpotqa` (Multi-hop Wiki), `trivia_qa` (Noisy Web/Wiki Factoid), `narrativeqa` (Long-context Story), `squad_v2` (Short Extractive + Unanswerable), and `ms_marco` (Real Web Search).

### 8.1 Overall 5-Dataset Average Summary
- **Slope (`Tokens vs. Queries`):** `888.8 (±483.4)` $\rightarrow$ **`181.9 (±125.3)` tokens/query** (**4.89× flatter slope**, **`74.2% ± 13.7%`** compression).
- **Cumulative Mean ($Q=5$):** `4,572.0 (±2,660.1)` $\rightarrow$ **`898.4 (±476.1)` tokens**.
- **Quality:** EM **`0.200` $\rightarrow$ `0.280`** (`+8.0%`), F1 **`0.309` $\rightarrow$ `0.467`** (`+0.158`).
- **Variety vs. Variation:** Cross-dataset baseline load spans **7.64×** (`217.6` tok/q on `squad_v2` to `1,662.2` tok/q on `trivia_qa`), while within-dataset variation (`±1σ`) drops sharply on noisy loads (`trivia_qa`: `±501.5 → ±154.4`, `hotpotqa`: `±172.5 → ±46.1`).

### 8.2 Real-World Examples: Where the Mechanism Fits vs. Fails

#### Where It Fits Better Than Baseline (Verified Query Wins)
1. **Noisy Web/Trivia Distractor Removal (`trivia_qa q[3], q[4]`):**
   - `q[3]` (*"Who had a 70s No 1 hit with Kiss You All Over?"*): Full Context (`731` tokens) distracted the LLM into `'Jimmy Stokley'` (`F1 = 0.00`); Provence (`104` tokens, `-85.8%`) recovered exact `'Exile'` (`F1 = 1.00`).
   - `q[4]` (*"What claimed the life of singer Kathleen Ferrier?"*): Full Context (`1,836` tokens) produced verbose output (`F1 = 0.11`); Provence (`211` tokens, `-88.5%`) produced exact `'Cancer'` (`F1 = 1.00`).
2. **Narrative Distractor Mitigation (`narrativeqa q[1]`):**
   - *"WHAT NAME WAS CYNTHIA MORE FAMOUSLY KNOWN BY?"*: Baseline (`461` tokens) hallucinated `'Queen Elizabeth'` (`F1 = 0.00`); Provence (`110` tokens) answered `'Diana'` (`F1 = 0.67`).
3. **Multi-Doc Entity Disambiguation (`hotpotqa q[4]`):**
   - *"The director of the romantic comedy 'Big Stone Gap' is based in what New York city?"*: Baseline (`1,365` tokens) picked producer `'Donna Gigliotti'` (`F1 = 0.00`); Provence (`197` tokens) answered `'New York City'` (`F1 = 0.75`).

#### Where the Mechanism Fails in the Graph & on Real Queries
1. **Steep Pruned Slope on Broad/List Search Queries (`ms_marco q[3], q[4]`):**
   - In the zoomed `0–2,000` token graph, `ms_marco` rises steeply (`m = 425.9` tok/q) because queries like `q[3]` (*"what can urinalysis detect"*) force Provence to retain `677` of `963` tokens (`29.7%` savings), while `q[4]` (*"what is vitamin a used for"*) drops valid list items (`F1: 0.24 → 0.13`).
2. **Multi-Hop Bridge Sentence Deletion (`hotpotqa q[3]`, `musique q[0..4]`):**
   - `hotpotqa q[3]` (*"Are the Laleli Mosque and Esma Sultan Mansion located in the same neighborhood?"*): Pruning (`1,058 → 177` tokens) removed one neighborhood reference and flipped `'No...'` (`F1 = 0.14`) to `'Yes...'` (`F1 = 0.00`).
   - `musique`: Over-compression (`95.5%`, `11,162 → 498` tokens) stripped sequential hop bridges (`0.00` EM/F1 across all 5 queries).
3. **Score/Numerical Discourse Loss (`drop q[0], q[2]`):**
   - `drop q[2]` (*"Which team won the game?"*): Baseline (`255` tokens) got `'The Raiders won the game.'` (`F1 = 0.50`); pruning (`145` tokens) dropped the winning score line and hallucinated `'The Houston Texans won the game.'` (`F1 = 0.00`).
4. **Hardware & Short-Context Latency Crossover:**
   - When Provence runs on CPU with `512`-token chunking against a small local LLM (`0.5B`), `equiv_prune_cost` exceeds `tokens_saved` on multi-chunk datasets (`26` flagged queries in `failure_analysis_10datasets.json`); positive Net Savings requires GPU pruning (as in Phase 1 Colab: `+520,207` tokens) or high-cost API LLMs.
