# Project 08 - AI Text Detector: Submission

**GitHub repository:** <https://github.com/faridhasan007/ai-detector-api>

**Trained model artifacts:** `<Git LFS in repo / Hugging Face / Drive link + instructions: place bert_ai_detector.pt, config.json, tokenizer/ in artifacts/>`

**Model:** DistilBERT (`distilbert-base-uncased`), fully fine-tuned, max length 512
**Dataset:** DAIGT Proper Train Dataset - `train_drcat_04.csv` (thedrcat, Kaggle)
**Test accuracy:** `<xx.xx%>`  |  **Test F1 (AI class):** `<0.xxxx>`

## API endpoints
- `GET /` - API name and description
- `GET /health` - application/model readiness
- `POST /predict` - body `{"text": "..."}` → `{"label": "HUMAN"|"AI", "confidence": 0-1}`

## Screenshot of successful /predict response
`<attach screenshot>`

*Predictions are model estimates, not proof of authorship.*
