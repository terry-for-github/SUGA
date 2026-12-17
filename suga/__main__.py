"""Compare two scene graphs without loading model weights."""

import argparse
import json
from pathlib import Path

from .metrics import score, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    compare = commands.add_parser("score", help="Score a prediction against a target")
    compare.add_argument("prediction", type=Path)
    compare.add_argument("target", type=Path)
    args = parser.parse_args()
    prediction = validate(json.loads(args.prediction.read_text()))
    target = validate(json.loads(args.target.read_text()))
    print(json.dumps(score(prediction, target), indent=2))


if __name__ == "__main__":
    main()
