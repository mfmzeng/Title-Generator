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
Input:  generate title: <narrative text>
Output: <title>
```

At inference, sampling returns **multiple title candidates**.

## Datasets

Sources are loaded and merged in `titleGenerator_updated.ipynb`:

| Source | Mapping |
|--------|---------|
| [afoland/chapterized_PG](https://huggingface.co/datasets/afoland/chapterized_PG) | chapter text → chapter title |
| [FareedKhan/1k_stories_100_genre](https://huggingface.co/datasets/FareedKhan/1k_stories_100_genre) | short story → title |

## Genre classifier + instruction RAG

A TF-IDF + LogisticRegression classifier maps chapter text to a coarse genre (`config/genres.json`).
Those labels retrieve genre-specific title-judging instructions from
`data/judge_instructions/instructions.jsonl` (embedding RAG via MiniLM, lexical fallback).

```powershell
.\.venv\Scripts\python.exe scripts\train_genre_classifier.py
```

The model is saved at `models/genre-classifier/genre_classifier.joblib`. The judge cell injects retrieved
instructions into the NVIDIA NIM prompt; the same helpers are exposed as tools:
`classify_chapter_genre` and `retrieve_judge_instructions`.

## Evaluation (LLM-as-a-Judge)

ROUGE/BLEU are a poor fit for creative titles, so evaluation uses **NVIDIA NIM** (OpenAI-compatible API).

Configure models in [`config/llm.json`](config/llm.json):

| Role | Model |
|------|-------|
| Query refinement + synthesis | `meta/llama-3.1-8b-instruct` |
| Field extraction (default judge) | `nvidia/nemotron-3-nano-30b-a3b` |
| Ambiguous rounds | `nvidia/nemotron-3-super-120b-a12b` |

Set `NVIDIA_API_KEY` in `.env`. If the key is missing or `LLM_ENABLED=false`, judging falls back to **regex/rules** (no LLM).

Each title is scored **1–5** on **relevance**, **creativity**, and **grammar**; `overall` is their mean. The judge must call the `record_title_quality` **tool** so arguments are valid JSON, then `jsonschema` re-validates locally. Reference titles are scored as a baseline. A notebook widget supports **human overrides** before exporting CSV under `data/llm_judge/`.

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

1. Run training cells (or skip if `t5-title-generator-final/` is already present).
2. Run the interactive demo cell to generate titles.
3. Run the **LLM-as-a-Judge** cells to score held-out generations and optionally review with the human-supervision widget.

## Project layout

| File | Purpose |
|------|---------|
| `titleGenerator_updated.ipynb` | Full pipeline + demo + LLM judge |
| `config/llm.json` | NVIDIA NIM models / judge settings |
| `config/genres.json` | Coarse genre taxonomy + fine→coarse map |
| `genre_rag/` | Genre classifier + instruction RAG tools |
| `data/judge_instructions/` | Genre-specific judging instruction corpus |
| `models/genre-classifier/` | Trained genre classifier artifact |
| `t5-title-generator-final/` | Fine-tuned T5 checkpoint |
| `requirements.txt` | Python dependencies |
| `data/llm_judge/` | Judge score CSV/JSON (generated) |
