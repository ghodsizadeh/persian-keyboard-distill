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
| **2** | `02_baseline_teacher_vs_student.ipynb` *(next)* | Benchmark Big Teacher (Gemini / OpenAI) vs. Tiny Pretrained Student (zero-shot) | *Coming next* |
| **3** | `03_distillation_data_factory.ipynb` *(upcoming)* | Synthetic Persian + Pinglish dataset generation, rejection sampling & leakage checks | *Upcoming* |
| **4** | `04_finetune_student.ipynb` *(upcoming)* | Fine-tune a tiny pretrained model (LoRA/SFT) **and** train a custom ~30MB Persian model | *Upcoming* |
| **5** | `05_beat_the_teacher.ipynb` *(upcoming)* | Error analysis, hard-example mining, quantization (INT8/INT4), & interactive keyboard demo | *Upcoming* |

## Repo Layout
- `data/eval_benchmark.jsonl` — 60-example v0.1 golden eval set (`next_word`, `prefix_completion`, `pinglish_to_persian`)
- `src/persian_text.py` — Persian character normalization (`ي`/`ك` → `ی`/`ک`), ZWNJ handling, prefix matching
- `src/eval_harness.py` — Top-1, Top-3, Lenient Top-3, MRR@3, Prefix Validity, slice breakdowns, latency
- `src/model_budget.py` — Parameter & memory footprint calculator (FP16 / INT8 / INT4) for designing a ~30MB Transformer
- `notebooks/` — Progressive Google Colab notebooks
- `tests/` — Automated unit tests for the eval harness and benchmark

## Opening Private Repo Notebooks in Google Colab
Since this is a private repository:
1. Open [Google Colab](https://colab.research.google.com/)
2. Go to **File → Open notebook → GitHub**
3. Check **"Include private repos"** and authorize GitHub
4. Select `ghodsizadeh/persian-keyboard-distill` and open `notebooks/01_tokenizers_and_eval_harness.ipynb`
