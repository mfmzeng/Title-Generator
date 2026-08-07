# Chapter Title Generator

**Michael Zeng, Andrew Wang, Lakshana Kathirkamaranjan, Peri Gandhi**

Supervised **T5-Small** seq2seq system that suggests creative chapter titles from narrative text.

## Problem

Authors often struggle to name chapters in a way that fits tone, genre, and events. This tool reads a passage and proposes one or more title candidates so writers can stay in flow.

## Approach

We fine-tune **`google-t5/t5-small`** (encoder–decoder) with Hugging Face `Seq2SeqTrainer`:

| Component | Role |
|-----------|------|
| **Encoder** | Reads chapter / story text → content representation |
| **Decoder** | Generates a title token-by-token (sampling at inference) |

**Instruction format**

```
Input: <narrative text>
Output: <titles>
```

At inference, sampling returns **multiple title candidates**.

## Datasets

Sources are loaded and merged in `titleGenerator_updated.ipynb`:

| Source | Mapping |
|--------|---------|
| [afoland/chapterized_PG](https://huggingface.co/datasets/afoland/chapterized_PG) | chapter text → chapter title |
| [FareedKhan/1k_stories_100_genre](https://huggingface.co/datasets/FareedKhan/1k_stories_100_genre) | short story → title |

## Genre classifier + instruction RAG

Trained on Mike Russell’s Kaggle dataset
[10,000 Books and Their Genres (standardized)](https://www.kaggle.com/datasets/michaelrussell4/10000-books-and-their-genres-standardized):

| Source | Role |
|--------|------|
| Project Gutenberg | Full public-domain book text |
| Goodreads | Community genre labels (multi-label, noisy at chapter level) |
| Kaggle packaging | Listed as CC0 — still document dual provenance for your course |

Pipeline (`genre_rag/kaggle_books.py`):

1. Filter toward fiction books  
2. Strip Gutenberg boilerplate  
3. Split into chapters / windows (chapters **inherit** book genres — noisy)  
4. Map Goodreads tags → **all matching** coarse genres (`config/genres.json`) — multi-label  
5. **Book-level** train/test split (no chapter leakage)  
6. Train TF-IDF + One-vs-Rest multi-label classifier → `models/genre-classifier/`

Metrics to watch: **micro/macro/samples F1** (subset accuracy is strict exact-set match and will look low).

```powershell
.\.venv\Scripts\python.exe scripts\train_genre_classifier.py
```

First run downloads the Kaggle dataset via `kagglehub` (~1.3GB archive). Prepared chapter JSONL is cached under `data/genre_chapters/` (gitignored).

The judge **stacks** one title-evaluation prompt per predicted genre (plus a global baseline) in confidence order. Tools: `classify_chapter_genre` and `retrieve_judge_instructions`.

## Evaluation (LLM-as-a-Judge)

ROUGE/BLEU are a poor fit for creative titles, so evaluation uses an **LLM-as-a-judge agent** on **NVIDIA NIM** (OpenAI-compatible API). The judge pipeline lives in the main notebook, is configured for NIM models and tool-calling behavior, and is extended by the local **genre RAG** package (multi-label genre classification plus stacked genre-specific judging prompts).

| Role | Model |
|------|-------|
| Default judge + refine/synthesize | `meta/llama-3.1-8b-instruct` |
| Field extraction (optional) | `nvidia/nemotron-3-nano-30b-a3b` |
| Ambiguous rounds (optional) | `nvidia/nemotron-3-super-120b-a12b` |

Set `NVIDIA_API_KEY` in `.env`. If the key is missing or `LLM_ENABLED=false`, judging falls back to **regex/rules** (no LLM).

Each title is scored **1–5** on **relevance**, **creativity**, and **grammar**; `overall` is their mean. The judge must call the `record_title_quality` **tool** so arguments are valid JSON, then `jsonschema` re-validates locally. Genre tools (`classify_chapter_genre`, `retrieve_judge_instructions`) inject stacked per-genre rubrics before scoring. Reference titles are scored as a baseline. A notebook widget supports **human overrides** before exporting scores.

## Setup

```powershell
cd C:\Users\joe\Desktop\Title-Generator
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
HF_TOKEN=your_huggingface_token
NVIDIA_API_KEY=your_nvidia_nim_key
LLM_ENABLED=true
```

`HF_TOKEN` is used for dataset downloads. `NVIDIA_API_KEY` powers the LLM judge (from [build.nvidia.com](https://build.nvidia.com/)). Set `LLM_ENABLED=false` to force the regex/rules fallback.

## Usage

Open `titleGenerator_updated.ipynb` in Jupyter or VS Code/Cursor.
To run LLM-as-a-Judge, copy all the cells from titleEvaluator.ipyng and paste them IN ORDER after the last cell inside titleGenerator_updated.ipynb

1. Run training cells (or skip if `t5-title-generator-final/` is already present).
2. Run the interactive demo cell to generate titles.
3. Run the pasted **LLM-as-a-Judge** cells to score held-out generations and optionally review with the human-supervision widget.

## Project layout

| File | Purpose |
|------|---------|
| `titleGenerator_updated.ipynb` | Full pipeline |
| `titleEvaluator.ipynb` | demo + LLM-as-a-judge |
| `config/llm.json` | NVIDIA NIM models / judge settings |
| `config/genres.json` | Coarse genre taxonomy + fine→coarse map |
| `genre_rag/` | Genre classifier + instruction RAG tools |
| `data/judge_instructions/` | Genre-specific judging instruction corpus |
| `models/genre-classifier/` | Trained genre classifier artifact |
| `t5-title-generator-final/` | Fine-tuned T5 checkpoint |
| `requirements.txt` | Python dependencies |
| `data/llm_judge/` | Judge score CSV/JSON (generated) |
