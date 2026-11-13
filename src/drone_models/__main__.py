"""Catalog, download and integrity commands; no inference imports needed."""
import argparse
import json
import sys
from urllib.error import URLError

from .catalog import ModelError, get_model_spec, load_catalog
from .weights import fetch_weights, verify_weights
from .viewer import configure_arguments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the collected drone-trained models")
    inspect = commands.add_parser("inspect", help="Show pinned metadata for one model")
    inspect.add_argument("model_id")
    configure_arguments(commands.add_parser("viewer", help="Watch original video beside live model predictions"))
    for name in ("fetch", "verify"):
        command = commands.add_parser(name)
        command.add_argument("model_ids", nargs="*")
        command.add_argument("--all", action="store_true")
        command.add_argument("--weights-dir", default="models/weights")
        if name == "fetch":
            command.add_argument("--force", action="store_true", help="Replace a cached file only after the new download verifies")
    args = parser.parse_args(argv)
    try:
        catalog = load_catalog()
        if args.command == "viewer":
            from .viewer import launch
            return launch(args)
        if args.command == "list":
            for spec in catalog.values():
                print(f"{spec['id']:24} {spec['architecture']:10} {spec['size_bytes']/1_000_000:7.2f} MB  {spec['license']}")
            return 0
        if args.command == "inspect":
            print(json.dumps(get_model_spec(args.model_id, catalog), indent=2))
            return 0
        if bool(args.model_ids) == bool(args.all):
            parser.error("Choose one or more model IDs, or --all.")
        selected = list(catalog) if args.all else list(dict.fromkeys(args.model_ids))
        specs = [get_model_spec(model_id, catalog) for model_id in selected]
        for spec in specs:
            if args.command == "fetch":
                path = fetch_weights(spec, args.weights_dir, force=args.force)
            else:
                path = verify_weights(spec, args.weights_dir)
            print(f"verified {spec['id']}: {path}", flush=True)
        return 0
    except (ValueError, OSError, URLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
