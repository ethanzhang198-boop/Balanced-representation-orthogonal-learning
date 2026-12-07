"""Verify Table 9 on CUDA using the original fold initializations."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import revision3_torch_version_check as check


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--initial-weights", required=True, type=Path)
    parser.add_argument("--expected-multiprocessors", required=True, type=int)
    args, remaining = parser.parse_known_args()
    properties = torch.cuda.get_device_properties(0)
    if properties.multi_processor_count != args.expected_multiprocessors:
        raise RuntimeError(f"Expected {args.expected_multiprocessors} CUDA SMs, got {properties.multi_processor_count}.")
    weights = torch.load(args.initial_weights, map_location="cpu", weights_only=True)
    seed = json.loads(
        (check.ROOT / "outputs/exp02_empirical_core_ablation_full_crossfit/run_config.json").read_text()
    )["args"]["seed"]
    expected_seeds = {seed + 10_000 * fold: fold for fold in range(1, 4)}
    encountered = set()
    factory = check.core.make_model

    def from_reference(spec, features, model_args):
        fold = expected_seeds[torch.initial_seed()]
        if fold in encountered:
            raise RuntimeError(f"Repeated initialization for outer fold {fold}")
        encoder = factory(spec, features, model_args)
        encoder.load_state_dict(weights[fold], strict=True)
        encountered.add(fold)
        return encoder

    print("REFERENCE_INITIALIZATION", json.dumps({
        "sha256": file_sha256(args.initial_weights),
        "multiprocessors": properties.multi_processor_count,
        "gpu": properties.name,
        "capability": [properties.major, properties.minor],
    }), flush=True)
    with patch.object(check.core, "make_model", from_reference), patch.object(sys, "argv", [sys.argv[0], *remaining]):
        check.main()
    if encountered != set(weights):
        raise RuntimeError("Some fold initializations were not used.")


if __name__ == "__main__":
    main()
