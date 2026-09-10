"""Freeze site inlet hypotheses from an already imported API revision."""
import argparse
import json
from pathlib import Path
from thermoforge_data.chiller_inputs import build_inputs
from thermoforge_research.tools import ToolContext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--source-ref', required=True)
    parser.add_argument('--topology', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    ctx = ToolContext(vault_root=root/'vault', research_root=root/'research', models_root=root/'models', actor='operator')
    print(build_inputs(ctx, args.source_ref, json.loads(args.topology.read_text(encoding='utf-8'))))


if __name__ == '__main__':
    main()
