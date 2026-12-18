# Installation Guide

## Requirements
* Python **3.11** (recommended; 3.10–3.12 are supported).
* About 3 GB of free disk space for the environment, dataset cache and models.
* About 2 GB of free RAM for inference and about 2.5 GB for DistilBERT training.
* Optional: a CUDA GPU. CPU execution is fully supported.
* Internet access on the first run, to download TweetEval, `distilbert-base-uncased` and the NLTK VADER lexicon.

## 1. Create and activate a virtual environment
```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1
```
If you use `uv`: `uv venv --python 3.11 .venv`.

## 2. Install dependencies
```bash
python -m pip install --upgrade pip
# CPU-only PyTorch (smaller download):
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
* For an NVIDIA GPU, install a CUDA build of PyTorch first, following the selector at https://pytorch.org.
  Then run `python -m pip install -r requirements.txt`.
* `requirements.txt` ends with `-e .`, which installs the `daaf` package from `src/` in editable mode.

## 3. Verify the installation
```bash
python -c "import daaf, torch; print('daaf', daaf.__version__, '| CUDA:', torch.cuda.is_available())"
python -m pytest -q
```
Before the models are trained, tests that need them are reported as *skipped*. This is expected.

## 4. Register the Jupyter kernel (optional)
```bash
python -m ipykernel install --user --name daaf --display-name "Python 3 (DAAF)"
jupyter lab
```

## 5. Data and resources
| Resource | How it is obtained |
|---|---|
| TweetEval sentiment | Downloaded automatically by Stage 1 (`load_dataset("cardiffnlp/tweet_eval", "sentiment")`) and cached in `data/raw/` |
| Emoji Sentiment Ranking v1.0 | Included at `data/resources/emoji_lexicon/Emoji_Sentiment_Data_v1.0.csv` (CC BY-SA 4.0); checksum verified in Stage 3. Original: https://www.clarin.si/repository/xmlui/handle/11356/1048 |
| NLTK VADER lexicon | Downloaded automatically into `data/resources/nltk_data/` |
| `distilbert-base-uncased` | Downloaded automatically from the Hugging Face Hub by Stage 3/4 |

## 6. Build the models
1. Run notebooks 1 to 6 in order. See the README, *Notebook execution order*.
2. On a CPU, DistilBERT fine-tuning takes hours. To run it headless, use `python scripts/train_distilbert.py`
   after Stage 3. The Stage 4 notebook reuses the resulting checkpoint.

## 7. Start the application
```bash
streamlit run app.py
```

## Regenerating notebooks and presentations
The notebooks are generated from `scripts/build_stage_*.py` and the decks from `scripts/build_presentations.py`.
```bash
cd scripts && python build_stage_1_3.py && python build_stage_4.py && python build_stage_5.py && python build_stage_6.py
python scripts/build_presentations.py
```
