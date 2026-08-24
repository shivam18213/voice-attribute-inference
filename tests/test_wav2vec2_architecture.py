"""
Validates the custom age/gender head's forward-pass logic using a tiny,
randomly-initialized Wav2Vec2 config. This checks our architecture and
post-processing code is correct without requiring network access to
download the real pretrained weights (not available in this offline
sandbox, and not something every CI environment will have either). It
does NOT validate prediction accuracy -- only that shapes, imports, and
the age/bracket mapping logic behave as intended.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import Wav2Vec2Config  # noqa: E402

from app.inference.wav2vec2_model import AgeGenderModel, _age_value_to_bracket  # noqa: E402


def _tiny_config() -> "Wav2Vec2Config":
    return Wav2Vec2Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(32, 32),
        conv_stride=(5, 2),
        conv_kernel=(10, 3),
        num_feat_extract_layers=2,
        final_dropout=0.0,
    )


def test_age_gender_model_forward_shapes():
    config = _tiny_config()
    model = AgeGenderModel(config)
    model.eval()

    dummy_audio = torch.randn(1, 4000)  # raw waveform, batch of 1
    with torch.inference_mode():
        hidden_states, age_logits, gender_probs = model(dummy_audio)

    assert age_logits.shape == (1, 1)
    assert gender_probs.shape == (1, 3)
    assert hidden_states.dim() == 3
    # gender head ends in softmax -> probabilities must sum to 1
    assert torch.allclose(gender_probs.sum(dim=1), torch.tensor([1.0]), atol=1e-4)


@pytest.mark.parametrize(
    "age_years,expected_bracket",
    [(22, "18-30"), (40, "31-45"), (50, "46-60"), (70, "60+"), (150, "60+")],
)
def test_age_value_to_bracket(age_years, expected_bracket):
    bracket, _ = _age_value_to_bracket(age_years)
    assert bracket == expected_bracket
