# Meeting Sentiment Classification

Two-level sentiment classifier for meeting transcripts:

- **Utterance-level** — classifies each transcript sentence as `positive`, `negative`, or `neutral` using a fine-tuned DistilBERT model
- **Meeting-level** — classifies the overall meeting sentiment across 6 labels (`mixed-positive`, `mixed-negative`, `very-positive`, `positive`, `negative`, `very-negative`) using a SBERT embedding + sklearn ensemble

---

## Dataset

100 meeting folders, 6 JSON files each:

| File | Contents |
|---|---|
| `transcript.json` | Utterances with `sentimentType` labels (utterance model input/target) |
| `summary.json` | `overallSentiment`, `sentimentScore`, topics, action items (meeting model target) |
| `meeting-info.json` | Title, duration, participants |
| `speaker-meta.json` | Speaker ID → name map |
| `speakers.json` | Diarization list with timestamps |
| `events.json` | Join/leave events |

**Label distributions:**

Utterance-level (4,313 total):
```
neutral    56%
positive   27%
negative   17%
```

Meeting-level (100 total):
```
mixed-negative   33    mixed-positive   33
very-positive    21    positive          7
negative          4    very-negative     2
```

---

## Project Structure

```
meeting_sentiment/
├── requirements.txt
├── src/
│   ├── data_loader.py       # Load zip/directory → Meeting objects + DataFrames
│   ├── utterance_model.py   # DistilBERT fine-tuning (3-class)
│   └── meeting_model.py     # SBERT + sklearn ensemble (6-class or 3-class)
├── train.py                 # Training CLI
└── inference.py             # Inference CLI
```

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.9+. GPU is optional but speeds up DistilBERT training significantly.

---

## Training

### Utterance model (DistilBERT fine-tune, ~10 min on CPU / ~2 min on GPU)

```bash
python train.py --data /path/to/dataset.zip --skip-meeting
```

### Meeting model (sklearn ensemble, ~30 sec on CPU)

```bash
# 6-class (original labels)
python train.py --data /path/to/dataset.zip --skip-utterance

# 3-class bucketed: positive / mixed / negative  ← recommended given dataset size
python train.py --data /path/to/dataset.zip --skip-utterance --meeting-buckets
```

### Train both models

```bash
python train.py --data /path/to/dataset.zip
```

**All options:**

| Flag | Default | Description |
|---|---|---|
| `--data` | required | Path to `.zip` file or extracted directory |
| `--utterance-dir` | `models/utterance` | Where to save the utterance model |
| `--meeting-dir` | `models/meeting` | Where to save the meeting model |
| `--epochs` | `4` | Fine-tuning epochs for DistilBERT |
| `--batch-size` | `32` | Training batch size |
| `--meeting-buckets` | off | Collapse 6 meeting labels → 3 |
| `--skip-utterance` | off | Skip utterance model training |
| `--skip-meeting` | off | Skip meeting model training |

---

## Inference

Input can be a single meeting folder, multiple folders, or a full dataset.

```bash
# Both levels for one meeting
python inference.py --meeting /path/to/meeting_folder --pretty

# Utterance-level only
python inference.py --meeting /path/to/folder --mode utterance --pretty

# Meeting-level only
python inference.py --meeting /path/to/folder --mode meeting --pretty

# Multiple meeting folders
python inference.py --meeting /path/to/folder1 /path/to/folder2 --pretty

# Full dataset
python inference.py --dataset /path/to/dataset.zip --mode meeting
```

**Sample output (meeting-level):**

```json
{
  "01KQ7F58A2E07B857C24624D": {
    "meeting_level": {
      "meeting_title": "Competitive Landscape Review",
      "true_label": "mixed-positive",
      "predicted_label": "mixed-positive",
      "confidence": 0.7093,
      "all_scores": {
        "mixed-negative": 0.099,
        "mixed-positive": 0.7093,
        "negative": 0.0234,
        "positive": 0.0558,
        "very-negative": 0.0184,
        "very-positive": 0.0941
      }
    }
  }
}
```

**All options:**

| Flag | Default | Description |
|---|---|---|
| `--meeting` | — | One or more meeting folder paths |
| `--dataset` | — | Full dataset zip or directory |
| `--mode` | `both` | `utterance`, `meeting`, or `both` |
| `--utterance-dir` | `models/utterance` | Path to trained utterance model |
| `--meeting-dir` | `models/meeting` | Path to trained meeting model |
| `--pretty` | off | Pretty-print JSON output |

---

## Model Details

### Utterance model

- **Base**: `distilbert-base-uncased`
- **Training**: 4 epochs, lr=2e-5, weighted cross-entropy loss (handles 56/27/17 class imbalance)
- **Input**: individual transcript sentences (max 128 tokens)
- **Output**: `neutral` | `positive` | `negative` + per-class probabilities

### Meeting model

- **Why not fine-tuning**: 100 samples across 6 classes (2 samples for `very-negative`) is too small for transformer fine-tuning
- **Features** (393 dimensions):
  - SBERT transcript embedding via `all-MiniLM-L6-v2` (384-dim, first 1500 chars)
  - Structural: duration, num_speakers, num_utterances, num_topics, num_action_items, sentimentScore
  - Utterance sentiment ratios: ratio_positive, ratio_negative, ratio_neutral
- **Classifier**: soft-voting ensemble of Logistic Regression + Random Forest + calibrated SVM, all with `class_weight='balanced'`
- **Evaluation**: stratified k-fold CV (k capped by smallest class size)

### Results

| Model | CV Weighted-F1 | CV Accuracy |
|---|---|---|
| Meeting 6-class | 0.64 ± 0.02 | 66% |
| Meeting 3-class (bucketed) | 0.78 ± 0.09 | 81% |

The 3-class bucketed model (`positive` / `mixed` / `negative`) is recommended for production use. The 6-class model's lower performance on `negative` and `very-negative` is expected given only 4 and 2 training samples respectively.

The utterance model performance depends on your hardware but typically reaches **0.80–0.85 weighted-F1** on the held-out validation split with 4 epochs of fine-tuning.
