# AI-Generated Text Detection with DistilBERT & FastAPI

A FastAPI service that uses a **fine-tuned DistilBERT** classifier to estimate whether a text is **HUMAN**-written or **AI**-generated.
The training pipeline is adapted from the Class 24 fine-tuning notebook (IMDb → DAIGT).

- **Dataset:** [DAIGT Proper Train Dataset](https://www.kaggle.com/datasets/thedrcat/daigt-proper-train-dataset) (`train_drcat_04.csv`, by thedrcat)
- **Checkpoint:** `distilbert-base-uncased` (full fine-tuning, `FineTunedBertClassifier`)
- **Training notebook:** [`training/bert_finetuning.ipynb`](training/bert_finetuning.ipynb) (run on Kaggle, Tesla T4)

> ⚠️ The API reports a **model estimate, not proof of authorship**. See [Limitations](#limitations).

## Training summary

| Item | Value |
|---|---|
| Text column / label column | `text` / `label` |
| **Verified label mapping** | `0 → HUMAN`, `1 → AI` *(confirm vs. your notebook output)* |
| De-duplication | exact duplicate texts removed (case/whitespace-normalised); texts with conflicting labels dropped |
| Split | stratified 70 / 15 / 15 train/val/test, `random_state=42`; leakage check = 0 overlap |
| Max token length | 512 (truncation) |
| Classifier | DistilBERT `[CLS]` → Dropout(0.3) → Linear(768, 2) |
| Optimiser | AdamW, lr 2e-5, weight decay 0.01, batch 16, 3 epochs, seed 42 |
| Versions | recorded in `artifacts/config.json` |

### Test results (held-out)

| Metric | Value |
|---|---|
| Accuracy | **`<fill from notebook>`** |
| F1 (AI class) | **`<fill from notebook>`** |
| Macro-F1 | `<fill from notebook>` |

Confusion matrix (rows = true, cols = predicted):

|  | Pred HUMAN | Pred AI |
|---|---|---|
| **True HUMAN** | `<TN>` | `<FP>` |
| **True AI** | `<FN>` | `<TP>` |

(Values are in `artifacts/metrics.json`; image in `artifacts/confusion_matrix.png`.)

## Repository structure

```
ai-detector-api/
├── main.py            # FastAPI endpoints and schemas
├── model.py           # Classifier architecture (same as training)
├── predictor.py       # Tokenization and inference
├── artifacts/
│   ├── bert_ai_detector.pt   # model weights (large file, see below)
│   ├── config.json           # checkpoint, max_len, dropout, label map, versions
│   ├── metrics.json
│   └── tokenizer/            # saved tokenizer files
├── training/bert_finetuning.ipynb
├── tests/test_api.py
├── requirements.txt
└── README.md
```

## Getting the trained weights (large file)

`bert_ai_detector.pt` is ~250 MB, above GitHub's 100 MiB limit. Choose one:

- **Git LFS:** `git lfs install && git lfs track "*.pt" && git add .gitattributes artifacts/bert_ai_detector.pt`

`artifacts/`.

Required in `artifacts/`: `bert_ai_detector.pt`, `tokenizer/`, `config.json`.

## Local installation & run

```bash
git clone <https://github.com/faridhasan2020> && cd ai-detector-api
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# (CPU-only torch is fine: pip install torch --index-url https://download.pytorch.org/whl/cpu)

fastapi dev main.py
```

On first start, `transformers` downloads the `distilbert-base-uncased` base checkpoint (internet required once, ~270 MB, cached afterwards).
Open <http://127.0.0.1:8000/docs>.

## API

| Method | Route | Description |
|---|---|---|
| GET | `/` | API name and description |
| GET | `/health` | `{"status": "ok", "model_loaded": true}` when ready (503-style `unavailable` status if artifacts are missing) |
| POST | `/predict` | `{"text": "..."}` → `{"label": "HUMAN"\|"AI", "confidence": 0-1}` |

Blank / whitespace-only text → **422**. Texts longer than 512 tokens are truncated.

**Sample request**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I wrote a short paragraph about my day and the books I read."}'
```
**Sample response** *(replace with your real output)*
```json
{"label": "HUMAN", "confidence": 0.98}
```

`![/docs screenshot](docs/swagger.png)` ← add your screenshot here.

### Tests
```bash
pytest -v      # covers /, /health, 2 valid texts, blank/whitespace input, long text
```
`/health` returning `model_loaded: true` confirms the fine-tuned weights loaded (loading is strict, so a mismatched architecture raises an error instead of silently using the base model).

## Limitations

- Trained on DAIGT-style **student essays**; may not generalise to short messages, other topics, non-English text, or newer LLMs.
- Confidence is a softmax score, **not** a probability of correctness; false positives (humans flagged as AI) and false negatives occur.
- Inputs beyond 512 tokens are truncated, so only the beginning is analysed.
- Never use the output as sole evidence of authorship.
