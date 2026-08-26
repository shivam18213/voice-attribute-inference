from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Wav2Vec2Processor

from app.audio.ingestion import decode_audio_bytes
from app.inference.wav2vec2_model import AGE_BRACKETS, GENDER_LABELS, AgeGenderModel


GENDER_TO_ID = {
    "female": 1,
    "female_feminine": 1,
    "male": 2,
    "male_masculine": 2,
}
AGE_TO_YEARS = {
    "teens": 20.0,
    "twenties": 25.0,
    "thirties": 35.0,
    "fourties": 45.0,
    "forties": 45.0,
    "fifties": 55.0,
    "sixties": 65.0,
    "seventies": 75.0,
    "eighties": 85.0,
    "nineties": 95.0,
}


@dataclass(frozen=True)
class Example:
    audio_path: Path
    gender_id: int
    age_years: float | None


def normalize_gender(value: str | None) -> int | None:
    if not value:
        return None
    value = value.strip().lower()
    return GENDER_TO_ID.get(value)


def normalize_age(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip().lower()
    if value in AGE_TO_YEARS:
        return AGE_TO_YEARS[value]
    for lo, hi, _ in AGE_BRACKETS:
        if value in {f"{lo}-{hi}", f"{lo}_{hi}"}:
            return (lo + hi) / 2.0
    try:
        age = float(value)
    except ValueError:
        return None
    return age if 0.0 < age < 130.0 else None


def read_common_voice(tsv_path: Path, clips_dir: Path, max_rows: int | None) -> list[Example]:
    examples: list[Example] = []
    with tsv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            gender_id = normalize_gender(row.get("gender") or row.get("sex"))
            if gender_id is None:
                continue
            relative_path = row.get("path") or row.get("audio")
            if not relative_path:
                continue
            audio_path = clips_dir / relative_path
            if not audio_path.exists():
                continue
            examples.append(
                Example(
                    audio_path=audio_path,
                    gender_id=gender_id,
                    age_years=normalize_age(row.get("age")),
                )
            )
            if max_rows and len(examples) >= max_rows:
                break
    return examples


def split_examples(examples: list[Example], val_fraction: float, seed: int) -> tuple[list[Example], list[Example]]:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    val_size = max(1, int(len(shuffled) * val_fraction))
    return shuffled[val_size:], shuffled[:val_size]


class AudioDataset(Dataset):
    def __init__(self, examples: list[Example], sample_rate: int, max_seconds: float):
        self.examples = examples
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        example = self.examples[index]
        audio = decode_audio_bytes(example.audio_path.read_bytes(), target_sr=self.sample_rate)
        if len(audio) > self.max_samples:
            start = random.randint(0, len(audio) - self.max_samples)
            audio = audio[start : start + self.max_samples]
        return {
            "audio": audio.astype(np.float32),
            "gender_id": example.gender_id,
            "age": None if example.age_years is None else example.age_years / 100.0,
        }


class Collator:
    def __init__(self, processor: Wav2Vec2Processor, sample_rate: int):
        self.processor = processor
        self.sample_rate = sample_rate

    def __call__(self, batch):
        inputs = self.processor(
            [item["audio"] for item in batch],
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=True,
        )
        gender_ids = torch.tensor([item["gender_id"] for item in batch], dtype=torch.long)
        age_values = torch.tensor(
            [0.0 if item["age"] is None else item["age"] for item in batch],
            dtype=torch.float32,
        )
        age_mask = torch.tensor([item["age"] is not None for item in batch], dtype=torch.bool)
        return {
            "input_values": inputs.input_values,
            "gender_ids": gender_ids,
            "age_values": age_values,
            "age_mask": age_mask,
        }


def set_trainable_layers(model: AgeGenderModel, unfreeze_encoder: bool) -> None:
    for parameter in model.wav2vec2.parameters():
        parameter.requires_grad = unfreeze_encoder
    for parameter in model.age.parameters():
        parameter.requires_grad = True
    for parameter in model.gender.parameters():
        parameter.requires_grad = True


def batch_loss(model: AgeGenderModel, batch: dict, device: torch.device, age_loss_weight: float):
    input_values = batch["input_values"].to(device)
    gender_ids = batch["gender_ids"].to(device)
    age_values = batch["age_values"].to(device)
    age_mask = batch["age_mask"].to(device)

    _, age_logits, gender_probs = model(input_values)
    gender_loss = F.nll_loss(torch.log(gender_probs.clamp_min(1e-8)), gender_ids)
    age_loss = torch.tensor(0.0, device=device)
    if age_loss_weight > 0 and age_mask.any():
        age_loss = F.mse_loss(age_logits.squeeze(-1)[age_mask], age_values[age_mask])
    return gender_loss + age_loss_weight * age_loss


@torch.inference_mode()
def evaluate(model: AgeGenderModel, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    correct = 0
    total = 0
    confusion = {label: {inner: 0 for inner in GENDER_LABELS} for label in GENDER_LABELS}
    for batch in tqdm(loader, desc="eval", leave=False):
        input_values = batch["input_values"].to(device)
        gender_ids = batch["gender_ids"].to(device)
        _, _, gender_probs = model(input_values)
        predictions = torch.argmax(gender_probs, dim=1)
        correct += int((predictions == gender_ids).sum().item())
        total += int(gender_ids.numel())
        for expected, predicted in zip(gender_ids.cpu().tolist(), predictions.cpu().tolist()):
            confusion[GENDER_LABELS[expected]][GENDER_LABELS[predicted]] += 1
    return {"gender_accuracy": correct / total if total else math.nan, "confusion": confusion}


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    examples = read_common_voice(args.tsv, args.clips_dir, args.max_rows)
    if len(examples) < 20:
        raise SystemExit(f"Need at least 20 labeled clips, found {len(examples)}")

    train_examples, val_examples = split_examples(examples, args.val_fraction, args.seed)
    device = torch.device(args.device)
    processor = Wav2Vec2Processor.from_pretrained(args.base_model)
    model = AgeGenderModel.from_pretrained(args.base_model).to(device)
    set_trainable_layers(model, args.unfreeze_encoder)

    train_loader = DataLoader(
        AudioDataset(train_examples, args.sample_rate, args.max_seconds),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=Collator(processor, args.sample_rate),
    )
    val_loader = DataLoader(
        AudioDataset(val_examples, args.sample_rate, args.max_seconds),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=Collator(processor, args.sample_rate),
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, device, args.age_loss_weight)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        metrics = evaluate(model, val_loader, device)
        metrics["train_loss"] = total_loss / max(1, len(train_loader))
        print(json.dumps(metrics, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    saved_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output_dir / "training_args.json").write_text(json.dumps(saved_args, indent=2), encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the age/gender model with Common Voice TSV data.")
    parser.add_argument("--tsv", type=Path, required=True, help="Path to validated.tsv/train.tsv from Common Voice.")
    parser.add_argument("--clips-dir", type=Path, required=True, help="Path to the Common Voice clips directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("models/common-voice-age-gender"))
    parser.add_argument("--base-model", default="audeering/wav2vec2-large-robust-24-ft-age-gender")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-seconds", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--age-loss-weight", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--unfreeze-encoder", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
