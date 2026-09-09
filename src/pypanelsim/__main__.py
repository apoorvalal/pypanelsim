"""Inspect presets and draw a small diagnostic panel from the command line."""

from __future__ import annotations

import argparse
import json

from . import designs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover and inspect pypanelsim designs."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List built-in families as JSON")
    describe = commands.add_parser(
        "describe", help="Show accepted parameters and defaults as JSON"
    )
    describe.add_argument("name", help="Family from the list command")
    describe.add_argument(
        "--variant", help="Variant whose parameters should be described"
    )
    sample = commands.add_parser(
        "sample", help="Draw a panel and print its summary as JSON"
    )
    sample.add_argument("name", help="Family from the list command")
    sample.add_argument("--variant")
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument(
        "--parameters", default="{}", help="JSON object of configuration parameters"
    )
    args = parser.parse_args()
    try:
        if args.command == "list":
            result = [
                {
                    key: value
                    for key, value in designs.describe(name).items()
                    if key in {"name", "description", "variants"}
                }
                for name in designs.available()
            ]
        elif args.command == "describe":
            result = designs.describe(args.name, variant=args.variant)
        else:
            parameters = json.loads(args.parameters)
            if not isinstance(parameters, dict):
                raise ValueError("--parameters must be a JSON object")
            result = (
                designs.create(args.name, variant=args.variant, **parameters)
                .simulate(seed=args.seed)
                .summary()
            )
    except (TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
