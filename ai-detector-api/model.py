"""Classifier architecture - identical to FineTunedBertClassifier in the training notebook."""
import torch.nn as nn
from transformers import DistilBertModel

CHECKPOINT = "distilbert-base-uncased"


class FineTunedBertClassifier(nn.Module):
    """DistilBERT encoder (all layers trainable) + linear classification head."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3, checkpoint: str = CHECKPOINT):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(checkpoint)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        cls_output = self.dropout(cls_output)
        return self.classifier(cls_output)
