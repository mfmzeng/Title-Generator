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

## Evaluation (LLM-as-a-Judge)

ROUGE/BLEU are a poor fit for creative titles, so evaluation uses an external instruction-tuned LLM via Hugging Face Inference (`JUDGE_MODEL`, default `Qwen/Qwen2.5-7B-Instruct`).

Each title is scored **1–5** on **relevance**, **creativity**, and **grammar**; `overall` is their mean. Reference titles are scored as a baseline. A notebook widget supports **human overrides** before exporting CSV under `data/llm_judge/`.

## Setup

```powershell
cd C:\Users\joe\Desktop\Title-Generator
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root with `HF_TOKEN=your_huggingface_token` (dataset downloads + LLM judge). Optionally set `JUDGE_MODEL=...` to change the judge.

## Usage

Open `titleGenerator_updated.ipynb` in Jupyter or VS Code/Cursor.

1. Run training cells (or skip if `t5-title-generator-final/` is already present).
2. Run the interactive demo cell to generate titles.
3. Run the **LLM-as-a-Judge** cells to score held-out generations and optionally review with the human-supervision widget.

## Project layout

| File | Purpose |
|------|---------|
| `titleGenerator_updated.ipynb` | Full pipeline + demo + LLM judge |
| `t5-title-generator-final/` | Fine-tuned T5 checkpoint |
| `requirements.txt` | Python dependencies |
| `data/llm_judge/` | Judge score CSV/JSON (generated) |
