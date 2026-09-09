"""Run an explicit plate-exchanger manifest and persist development evidence.

Usage: python scripts/verify_thermal_component.py manifest.json evidence.json
No remote API, research session, or held-out evaluation is invoked.
"""
import argparse
import json
from pathlib import Path

from thermoforge_models.thermal_component import PlateExchanger
from thermoforge_research.thermal_boundary import run_plate_boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    component = PlateExchanger(**json.loads(args.manifest.read_text(encoding="utf-8")))
    report = run_plate_boundaries(component)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"certified": report["certified"], "rules": {
        k: v["status"] for k, v in report["rules"].items()}}))
    return int(any(r["status"] == "fail" for r in report["rules"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
