from __future__ import annotations

from pathlib import Path

from scripts.train_common_voice import normalize_age, normalize_gender, read_common_voice


def test_normalize_common_voice_labels():
    assert normalize_gender("male") == 2
    assert normalize_gender("female") == 1
    assert normalize_gender("other") is None
    assert normalize_age("thirties") == 35.0
    assert normalize_age("31-45") == 38.0
    assert normalize_age("not-provided") is None


def test_read_common_voice_keeps_labeled_existing_audio(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "a.mp3").write_bytes(b"audio")
    (clips / "missing.mp3").write_bytes(b"audio")
    tsv = tmp_path / "validated.tsv"
    tsv.write_text(
        "path\tgender\tage\n"
        "a.mp3\tmale\tthirties\n"
        "b.mp3\tmale\tthirties\n"
        "missing.mp3\tother\tthirties\n",
        encoding="utf-8",
    )

    examples = read_common_voice(Path(tsv), clips, max_rows=None)

    assert len(examples) == 1
    assert examples[0].audio_path == clips / "a.mp3"
    assert examples[0].gender_id == 2
    assert examples[0].age_years == 35.0
