# 🚀 Guide: Running 500-Query RAG Evaluation on Google Colab

This guide provides step-by-step instructions for running the **500-Query Budget-Aware RAG Optimization** evaluation on Google Colab.

---

## 📌 Summary of Changes (100 Queries → 500 Queries)
- **Dataset**: Sample increased from 100 to **500 questions** from the HotpotQA validation set (`distractor` split).
- **Incremental Checkpointing**: Saves progress every **10 queries** to disk/Google Drive (`checkpoints/`). If Colab disconnects, you can restart without losing work—it will resume immediately from where it left off.
- **VRAM Safety**: Automatically unloads models and frees CUDA cache between stages (`Baseline` → `Provence Pruning` → `Pruned LLM Eval`) to guarantee no Out-Of-Memory (OOM) errors on 15GB T4 GPUs.
- **Reporting**: Automatically outputs:
  - `presentation_results_500.md` (table formatted for your MTP report/slides)
  - `results_500.json` (detailed query-by-query predictions and scores)
  - `evaluation_500_summary.png` (token and accuracy charts)

---

## ⏱️ Estimated Time & Hardware Requirements

| GPU Type | Availability | Expected Runtime (500 Queries) | Recommendation |
| :--- | :--- | :--- | :--- |
| **NVIDIA T4** (15 GB VRAM) | **Free Tier** in Colab | ~4 to 5 hours | Fully supported. Mount Google Drive so checkpoints persist. |
| **NVIDIA A100 / L4** | **Colab Pro** (Compute Units) | ~45 to 60 minutes | Fast & seamless if you have Colab credits. |

---

## 🛠️ Step-by-Step Instructions

### Step 1: Open Google Colab and Upload the Notebook
1. Open your browser and go to [Google Colab](https://colab.research.google.com).
2. Click **Upload** (or **File** → **Upload notebook**).
3. Select `evaluation_500.ipynb` from your computer (located at `/home/harsh/Desktop/MTP/evaluation_500.ipynb`).

---

### Step 2: Enable GPU Hardware Acceleration
1. In the Colab top menu, navigate to:
   **Runtime** ➔ **Change runtime type**
2. Under **Hardware accelerator**, select:
   - **T4 GPU** (if using standard free Colab)
   - *OR* **A100 / L4 GPU** (if you have Colab Pro)
3. Click **Save**.
4. Run the first code cell:
   ```bash
   !nvidia-smi
   ```
   You should see your NVIDIA GPU (e.g. Tesla T4 with ~15GB memory).

---

### Step 3: Mount Google Drive (Recommended)
Colab free sessions may disconnect after long periods of inactivity. To prevent losing any progress:
1. Run the **Step 2 (Mount Google Drive)** cell in the notebook:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. Grant permission when prompted.
3. This creates a folder `MTP_500_Eval` on your Google Drive (`/content/drive/MyDrive/MTP_500_Eval`) where all checkpoints and final reports are continuously saved.

> 💡 **What if you don't want to use Drive?**
> Set `USE_GOOGLE_DRIVE = False` in that cell, and files will save to Colab's local temporary storage (`/content/MTP_500_Eval`).

---

### Step 4: Run the Evaluation
1. Run the remaining cells in order, or click **Runtime** ➔ **Run all**.
2. **Cell Breakdown**:
   - **Step 3**: Installs required packages (`transformers`, `bitsandbytes`, `datasets`, `accelerate`, etc.).
   - **Step 4**: Downloads the 500 HotpotQA validation questions and caches them.
   - **Step 5**: Loads Qwen2.5-7B-Instruct in 4-bit NF4 quantization.
   - **Step 6 (Stage 1)**: Runs the Full-Context Baseline evaluation on all 500 questions. Shows a live `tqdm` progress bar with running EM and F1 scores. Saves checkpoints every 10 questions.
   - **Step 7 (Stage 2)**: Runs the Provence reranker context pruner (`naver/provence-reranker-debertav3-v1`) to compress the contexts.
   - **Step 8 (Stage 3)**: Evaluates Qwen on the pruned contexts.
   - **Step 9 & 10**: Computes exact token savings, net savings accounting for latency overhead, displays the formatted presentation table, and saves the comparison plot.

---

### Step 5: What to Do If Disconnected (Resume Functionality)
If your Colab notebook disconnects or times out:
1. Reconnect to the GPU runtime (**Runtime** ➔ **Connect**).
2. Run the cells again from the top.
3. The script will detect existing files in `checkpoints/` and print:
   ```
   [Baseline] Resuming: 340 / 500 already done.
   ```
   It will skip already completed queries and immediately continue from query 341!

---

### Step 6: Accessing and Downloading the Final Results
When the notebook finishes, you will find:
1. `presentation_results_500.md` – Contains the clean Markdown table ready to paste into your MTP report or presentation slides.
2. `results_500.json` – Full machine-readable summary.
3. `evaluation_500_summary.png` – High-resolution comparison chart.

If Google Drive was mounted, these files are already in your Google Drive under `MTP_500_Eval`!
If running locally in Colab, open the file explorer on the left sidebar (folder icon), right-click the files, and click **Download**.

---

## 💡 Practical Colab Tips to Prevent Timeout
1. Keep the Google Colab browser tab open in a separate window.
2. Ensure your computer does not go into sleep mode while running.
3. You can leave the browser running in the background—since checkpointing is enabled every 10 queries, your progress is always safe.
