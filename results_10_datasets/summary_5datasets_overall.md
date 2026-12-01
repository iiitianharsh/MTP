# Overall 5-Dataset Average & Variety vs. Variation Analysis

To eliminate the flat-line distortion on the full-scale plot and isolate cross-domain **Variety vs. Variation**, the overall average and zoomed graphs aggregate **5 diverse load types** from `results_10_datasets/summary_10datasets.json`:

1. **`hotpotqa`** — Multi-hop distractor Wikipedia QA
2. **`trivia_qa`** — Noisy open-domain web/wiki factoid QA
3. **`narrativeqa`** — Long-context story comprehension
4. **`squad_v2`** — Short single-paragraph extractive QA (+ unanswerable)
5. **`ms_marco`** — Real-world web search passage RAG

## 1. Overall 5-Dataset Averages

| Metric | Full Context Baseline | Provence Pruned ($T=0.1$) | Margin / Effect |
| :--- | :---: | :---: | :---: |
| **Mean Slope ($dT/dQ$)** | `888.8` tok/q (`±483.4`) | `181.9` tok/q (`±125.3`) | **4.89× flatter** (`74.2% ± 13.7%` compression) |
| **Cumulative Mean ($Q=5$)** | `4,572.0` tokens (`±2,660.1`) | `898.4` tokens (`±476.1`) | **-3,673.6 tokens** |
| **Exact Match (EM)** | `0.200` | `0.280` | **+0.080 (+8.0%)** |
| **F1 Score** | `0.309` | `0.467` | **+0.158 (+15.8%)** |

## 2. Variety vs. Variation Breakdown

| Dataset (Load Type) | Base Mean ± Within-DS Std ($\sigma$) | Pruned Mean ± Within-DS Std ($\sigma$) | Compression | Slope (Base $\rightarrow$ Pruned) |
| :--- | :---: | :---: | :---: | :---: |
| `hotpotqa` (Multi-Hop Wiki) | `1,321.2 ± 172.5` | `159.6 ± 46.1` | 87.9% | `1,338.9 → 175.4` |
| `trivia_qa` (Noisy Factoid) | `1,662.2 ± 501.5` | `178.0 ± 154.4` | 89.3% | `1,460.4 → 100.5` |
| `narrativeqa` (Story Summary) | `461.6 ± 5.0` | `105.6 ± 15.1` | 77.1% | `461.5 → 112.9` |
| `squad_v2` (Short Extractive) | `217.6 ± 2.0` | `95.6 ± 4.6` | 56.1% | `217.4 → 95.0` |
| `ms_marco` (Web Search) | `909.4 ± 206.3` | `359.6 ± 177.3` | 60.5% | `965.8 → 425.9` |

- **Load Variety (Across the 5 Domains):** Raw input load spans a **7.64× range** (`217.6` tok/q on `squad_v2` to `1,662.2` tok/q on `trivia_qa`), whereas Provence compresses all 5 into a tighter band (`95.6` to `359.6` tok/q).
- **Load Variation (Within-Dataset `±1σ` Spread):** High-variance retrieval loads (`trivia_qa ±501.5`, `hotpotqa ±172.5`) have their token spread damped sharply (`±154.4` and `±46.1`), while `ms_marco` exhibits the steepest pruned slope (`425.9` tok/q) because web-search multi-passage answers retain more distinct sentences.

## 3. Graph Artifact
- [variety_variation_5datasets_zoomed.png](variety_variation_5datasets_zoomed.png)
