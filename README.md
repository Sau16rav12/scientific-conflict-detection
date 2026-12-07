# Detecting Scientific Conflicts with Prompting

Engineering with Generative AI — Assignment 1, Winter Semester 2026/27

## Objective

The aim of this project is to check whether an LLM can find and explain disagreements between research papers using only their abstracts. I use three paper pairs, four prompts and two models. In total, there are 24 experiments. The gold labels are the reference answers and are only used to check the results.

## Paper pairs

| Pair | Paper A | Paper B | Reference conflict type |
|---|---|---|---|
| 1 | [Informer (Zhou et al., 2021)](https://arxiv.org/abs/2012.07436) | [Are Transformers Effective for Time Series Forecasting? (Zeng et al., 2023)](https://arxiv.org/abs/2205.13504) | Methodological disagreement |
| 2 | [Deep learning rainfall-runoff predictions of extreme events (Frame et al., 2022)](https://doi.org/10.5194/hess-26-3377-2022) | [Unveiling the limits of deep learning models in hydrological extrapolation tasks (Baste et al., 2025)](https://doi.org/10.5194/hess-29-5871-2025) | Definition / scope mismatch |
| 3 | [Spatio-Temporal Graph Convolutional Networks (Yu et al., 2018)](https://www.ijcai.org/Proceedings/2018/0505.pdf) | [Do We Really Need Graph Neural Networks for Traffic Forecasting? (Liu et al., 2023)](https://arxiv.org/abs/2301.12603) | Outdated information (debatable) |

For Pair 2, the gold label also considers the published correction to Frame et al. For Pair 3, the newer paper questions whether GNNs are needed. It does not prove that the older results are wrong. The conflict type for this pair is open to discussion.

## Setup (Windows PowerShell)

I used Python 3.10. Open the terminal in the project folder and run:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create an API key at https://console.groq.com/keys. Add it as a Windows user environment variable named `GROQ_API_KEY`. Restart VS Code. Do not share the key or upload it to GitHub.

Check whether Python can find the key without printing it:

```powershell
python -c "import os; print(bool(os.getenv('GROQ_API_KEY')))"
```

## Run the experiments

```powershell
python main.py
```

The program uses GPT-OSS-20B (`openai/gpt-oss-20b`) and GPT-OSS-120B (`openai/gpt-oss-120b`) through Groq. Both use temperature 0, a maximum of 2048 completion tokens and JSON output.

The four prompts are:

- Zero-shot: directly ask the model to find the conflict.
- Structured: ask the model to compare claims, methods and results.
- Few-shot: give examples before asking the question.
- Definition-guided: explain the six conflict types before asking the model to choose one.

Both models receive the same titles and abstracts for every strategy. The program skips existing valid results and tries to complete missing or invalid results. API limits and model behavior can affect new runs.

To run all experiments again, back up the entire `results/` folder outside the project, remove the original folder and run `python main.py`. Review the new outputs again before scoring them.

## Evaluation

Python checks whether the output has the required JSON fields and whether the conflict type matches the gold label. Open `results/comparison/all_results.csv` and review these columns:

- `claim_correct_manual`: yes or no.
- `explanation_score_manual`: 1 (wrong) to 5 (as good as the reference answer).
- `notes_manual`: explain the mistakes or useful points.

The suggested scores were prepared with AI assistance and need to be checked by the author. A different conflict type is not always scientifically wrong because some categories overlap.

After saving the CSV, run:

```powershell
python main.py --evaluate-only
```

This updates the comparison tables without calling the API. Manual scores are kept if the reference and prediction have not changed.

## Project structure

```text
papers/pairs/                  # Full-text research PDFs
gold_labels/                   # Three reference JSON files
inputs/                        # Titles and abstracts
prompts/                       # Four full prompt templates
results/
  gpt-oss-20b/<strategy>/       # Results, raw text, prompts, metadata
  gpt-oss-120b/<strategy>/
  comparison/                  # Detailed and aggregated CSVs
main.py                        # Experiment and evaluation pipeline
requirements.txt
.gitignore
README.md
report.pdf
```

## Limitations and AI use

Only three paper pairs were tested. Two extra prompts were added after looking at the first results, so this is not a test on new paper pairs. Abstracts do not always include enough details about the experiments.

ChatGPT helped with finding papers, drafting gold labels, writing prompts and Python code, suggesting evaluation scores and writing the report. The actual experiment outputs came from the two GPT-OSS models through Groq. Gemini was tested during setup but returned service errors, so it was not used in the final experiments.
