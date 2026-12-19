"""Run a saved HyMoE-PD configuration from an arbitrary working directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "hymoe"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/top2.json")
    parser.add_argument("--input", help="Date-aligned CSV or Excel file")
    parser.add_argument("--output", help="Directory for experiment outputs")
    parser.add_argument("--epochs", type=int, help="Override epochs for a local trial")
    args = parser.parse_args()
    import future_flow_moe as moe
    from future_flow_moe_fixed import main as run_fixed
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    config["input"] = str(Path(args.input).resolve() if args.input else ROOT / config["input"])
    config["output_dir"] = str(Path(args.output).resolve() if args.output else ROOT / config["output_dir"])
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if not Path(config["input"]).is_file():
        parser.error(f"Input file does not exist: {config['input']}")
    run_fixed(moe.Config(**config))


if __name__ == "__main__":
    main()
