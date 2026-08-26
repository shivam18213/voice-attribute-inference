"""Primary Wav2Vec2 age/gender model wrapper.

The audEERING checkpoint returns age as a 0-1 value and gender
probabilities over [child, female, male]. The weights are CC BY-NC-SA
4.0, so the README calls out the commercial-use limitation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

from app.config import resolve_device

AGE_BRACKETS = [(0, 30, "18-30"), (31, 45, "31-45"), (46, 60, "46-60"), (61, 130, "60+")]
GENDER_LABELS = ["child", "female", "male"]  # softmax index order per model card


class ModelHead(nn.Module):
    """Small head used for both the age and gender outputs."""

    def __init__(self, config, num_labels: int):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    """Wav2Vec2 encoder plus the two checkpoint-compatible heads."""

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, len(GENDER_LABELS))
        self.init_weights()

    def forward(self, input_values: torch.Tensor):
        hidden_states = self.wav2vec2(input_values)[0]
        pooled = torch.mean(hidden_states, dim=1)
        logits_age = self.age(pooled)
        logits_gender = torch.softmax(self.gender(pooled), dim=1)
        return hidden_states, logits_age, logits_gender


def _age_value_to_bracket(age_years: float) -> tuple[str, float]:
    """Return the contract bracket and distance from its nearest edge."""
    for lo, hi, label in AGE_BRACKETS:
        if lo <= age_years <= hi:
            return label, min(abs(age_years - lo), abs(age_years - hi))
    if age_years > AGE_BRACKETS[-1][1]:
        return "60+", 10.0
    return "unknown", 0.0


class Wav2Vec2AgeGenderModel:
    """Load the checkpoint once and expose the pipeline's predict shape."""

    def __init__(self, model_name: str, device: str = "auto"):
        self.device = torch.device(resolve_device(device))
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = AgeGenderModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, audio: np.ndarray, sample_rate: int) -> dict:
        inputs = self.processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        input_values = inputs.input_values.to(self.device)

        _, age_logits, gender_probs = self.model(input_values)

        age_years = float(age_logits.squeeze().item()) * 100.0
        gender_probs_np = gender_probs.squeeze().detach().cpu().numpy()
        gender_idx = int(np.argmax(gender_probs_np))
        gender_raw = GENDER_LABELS[gender_idx]
        gender_conf = float(gender_probs_np[gender_idx])

        # The API contract has no child category, so keep that honest.
        gender_label = "unknown" if gender_raw == "child" else gender_raw

        age_bracket, boundary_dist = _age_value_to_bracket(age_years)
        # Farther from a bracket edge usually means a safer bracket call.
        age_conf = float(np.clip(0.5 + boundary_dist / 40.0, 0.3, 0.95))

        return {
            "gender": gender_label,
            "gender_confidence": round(gender_conf, 2),
            "age_bracket": age_bracket,
            "age_confidence": round(age_conf, 2),
            "raw_age_years": round(age_years, 1),
        }
