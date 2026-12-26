# Persian Keyboard Distillation Lab (~30MB Target)

A hands-on learning journey through **models, tokenizers, evals, distillation, and fine-tuning** — with one concrete, real-world objective:

> **Objective:** Build an ultra-lightweight (**~30MB**) mobile keyboard prediction model for **colloquial Persian + Pinglish** (next-word prediction, partial-word completion with proper `نیم‌فاصله` / ZWNJ, and Pinglish → Persian), distilled from a much larger teacher model — and push it to match or beat the teacher on our keyboard eval suite.

## Why This Project?
- **Real distillation motivation:** A mobile keyboard must be tiny and fast (<30MB, single-digit ms latency), so a giant cloud model isn't practical on-device.
- **Tokenizer math in action:** Non-Latin scripts like Persian expose how much a model's vocabulary size and tokenizer fertility affect both speed and size.
- **Textbook ML evals:** Top-1 Accuracy, Top-3 Hit Rate (Recall@3 for the 3 keyboard chips), MRR@3, Prefix Validity, ZWNJ Orthography, Latency (ms), and Model Footprint (MB).

## The 5-Notebook Colab Journey

| Stage | Notebook | Focus | Colab |
| :--- | :--- | :--- | :--- |
| **1** | [`01_tokenizers_and_eval_harness.ipynb`](notebooks/01_tokenizers_and_eval_harness.ipynb) | The 30MB size budget, Persian tokenizer fertility, golden eval benchmark & baseline harness | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ghodsizadeh/persian-keyboard-distill/blob/main/notebooks/01_tokenizers_and_eval_harness.ipynb) |
| **2** | [`02_baseline_teacher_vs_student.ipynb`](notebooks/02_baseline_teacher_vs_student.ipynb) | Benchmark Big Teacher (Gemini / OpenAI) vs. Tiny Pretrained Student (zero-shot) + error analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ghodsizadeh/persian-keyboard-distill/blob/main/notebooks/02_baseline_teacher_vs_student.ipynb) |
| **3** | `03_distillation_data_factory.ipynb` *(next)* | Synthetic Persian + Pinglish dataset generation, rejection sampling & leakage checks | *Coming next* |
| **4** | `04_finetune_student.ipynb` *(upcoming)* | Fine-tune a tiny pretrained model (LoRA/SFT) **and** train a custom ~30MB Persian model | *Upcoming* |
| **5** | `05_beat_the_teacher.ipynb` *(upcoming)* | Error analysis, hard-example mining, quantization (INT8/INT4), & interactive keyboard demo | *Upcoming* |

## Repo Layout
- `data/eval_benchmark.jsonl` — 60-example v0.1 golden eval set (`next_word`, `prefix_completion`, `pinglish_to_persian`)
- `src/persian_text.py` — Persian character normalization (`ي`/`ك` → `ی`/`ک`), ZWNJ handling, prefix matching
- `src/eval_harness.py` — Top-1, Top-3, Lenient Top-3, MRR@3, Prefix Validity, slice breakdowns, latency
- `src/model_budget.py` — Parameter & memory footprint calculator (FP16 / INT8 / INT4) for designing a ~30MB Transformer
- `src/prompts.py` — Shared system/user prompt contract and JSON/fallback suggestion parser
- `src/predictors.py` — Modular Gemini, OpenAI, HuggingFace, and Naive predictors with disk caching
- `src/run_eval.py` — Local & Colab CLI runner for benchmarking models and printing leaderboards
- `notebooks/` — Progressive Google Colab notebooks
- `tests/` — Automated unit tests for the eval harness, prompts, and predictors

## Running in Google Colab (Default)
Click either **Open In Colab** badge in the table above. Each notebook automatically clones/updates this repo into `/content/persian-keyboard-distill` and installs needed packages inside Colab (without affecting local environments).
- For **Stage 2**, select a GPU runtime (**Runtime → Change runtime type → T4/L4 GPU**) and add `GEMINI_API_KEY` (and optionally `OPENAI_API_KEY`) under **🔑 Secrets**.
- If you ever switch the repo to private, add a `GITHUB_TOKEN` Colab Secret and the setup cell will use it automatically.

## Running Locally (CLI or Jupyter)
```bash
# Install dependencies (only needed for Gemini/OpenAI/HF backends)
pip install -r requirements.txt

# Baseline #0 (no GPU or API key needed)
python3 src/run_eval.py --backend naive

# Teacher (Gemini or OpenAI)
export GEMINI_API_KEY="your-key"
python3 src/run_eval.py --backend gemini --model gemini-2.5-flash

# Tiny zero-shot Student (CPU / MPS / CUDA)
python3 src/run_eval.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct

# Compare all saved runs in a leaderboard
python3 src/run_eval.py --compare results/*.json
```
