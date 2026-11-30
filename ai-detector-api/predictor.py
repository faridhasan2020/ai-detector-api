"""Tokenization + inference. The model is loaded once and reused for every request."""
import json
from pathlib import Path

import torch
from transformers import DistilBertTokenizer

from model import CHECKPOINT, FineTunedBertClassifier

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
WEIGHTS_PATH = ARTIFACT_DIR / "bert_ai_detector.pt"
TOKENIZER_DIR = ARTIFACT_DIR / "tokenizer"
CONFIG_PATH = ARTIFACT_DIR / "config.json"

# Fallbacks must match the training notebook (config.json overrides them if present).
DEFAULT_CONFIG = {
    "checkpoint": CHECKPOINT,
    "max_len": 512,
    "dropout": 0.3,
    "num_classes": 2,
    "label_map": {"0": "HUMAN", "1": "AI"},
}


class AIDetector:
    def __init__(self):
        for p in (WEIGHTS_PATH, TOKENIZER_DIR):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing {p}. Download the trained artifacts (see README.md) first."
                )

        cfg = dict(DEFAULT_CONFIG)
        if CONFIG_PATH.exists():
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        self.config = cfg
        self.max_len = int(cfg["max_len"])
        self.label_map = {int(k): v for k, v in cfg["label_map"].items()}

        self.device = torch.device("cpu")
        self.tokenizer = DistilBertTokenizer.from_pretrained(str(TOKENIZER_DIR))

        self.model = FineTunedBertClassifier(
            num_classes=int(cfg["num_classes"]),
            dropout=float(cfg["dropout"]),
            checkpoint=cfg["checkpoint"],
        )
        state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)  # strict: fails loudly on architecture mismatch
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict:
        # Truncate to the training max length. Padding is dynamic: the attention mask makes
        # this equivalent to the fixed 512-token padding used during training.
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            probs = torch.softmax(logits, dim=1)[0]

        idx = int(probs.argmax().item())
        return {"label": self.label_map[idx], "confidence": round(float(probs[idx].item()), 6)}
