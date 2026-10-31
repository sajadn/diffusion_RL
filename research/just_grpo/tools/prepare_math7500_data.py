# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Prepare all 7500 ankner MATH training rows and preserve H4 MATH-500 validation."""

import argparse
import hashlib
import importlib.util
import io
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

DATASET = "ankner/math-500"
REVISION = "412eb03a7193aed402c5e4009fc958c66e61b937"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new dataset directory: {args.output}")
    # Use the pinned JustGRPO answer extractor, without its problem-length filter.
    reference_parser = args.reference_dir / "utils/parser.py"
    spec = importlib.util.spec_from_file_location(
        "justgrpo_reference_parser", reference_parser
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
        "data/train-00000-of-00001.parquet"
    )
    with urllib.request.urlopen(url, timeout=120) as response:
        source = response.read()
    raw_rows = pq.read_table(io.BytesIO(source)).to_pylist()
    if len(raw_rows) != 7500:
        raise ValueError(f"Expected 7500 source rows, got {len(raw_rows)}")
    records = [
        {"problem": row["problem"], "answer": module.extract_answer(row["solution"])}
        for row in raw_rows
    ]
    if any(not row["problem"] for row in records):
        raise ValueError("Empty training problem")
    validation_bytes = args.validation.read_bytes()
    validation = [
        json.loads(line) for line in validation_bytes.splitlines() if line.strip()
    ]
    if len(validation) != 500 or len({row["problem"] for row in validation}) != 500:
        raise ValueError("Expected all 500 unique validation problems")
    overlap = {row["problem"] for row in records} & {
        row["problem"] for row in validation
    }
    if overlap:
        raise ValueError(f"Training/validation overlap: {len(overlap)}")
    train_bytes = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in records
    ).encode()
    manifest = {
        "training_dataset": DATASET,
        "training_revision": REVISION,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "training_rows": len(records),
        "training_filter": None,
        "empty_reference_answers": sum(not row["answer"] for row in records),
        "answer_extractor": str(reference_parser),
        "answer_extractor_sha256": hashlib.sha256(
            reference_parser.read_bytes()
        ).hexdigest(),
        "training_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "validation_source": str(args.validation),
        "validation_dataset": "HuggingFaceH4/MATH-500",
        "validation_rows": len(validation),
        "validation_sha256": hashlib.sha256(validation_bytes).hexdigest(),
        "exact_train_validation_overlap": len(overlap),
    }
    args.output.mkdir(parents=True)
    (args.output / "train.jsonl").write_bytes(train_bytes)
    (args.output / "test.jsonl").write_bytes(validation_bytes)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
