"""Offline administration for device profiles. Restore never overwrites a root."""
import argparse
import json
from pathlib import Path
from thermoforge_v2.device_profiles import ProfileStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "import-preview", "import", "backup", "restore"])
    parser.add_argument("--research-root", required=True)
    parser.add_argument("--path", required=True, help="ZIP path or backup directory")
    args = parser.parse_args()
    if args.action == "restore":
        result = ProfileStore.restore_backup(args.path, args.research_root)
    else:
        store = ProfileStore(args.research_root)
        if args.action == "export":
            with Path(args.path).open("xb") as stream:
                stream.write(store.export_bundle())
            result = {"exported": args.path}
        elif args.action == "backup":
            result = store.backup(args.path)
        else:
            result = store.import_bundle(Path(args.path).read_bytes(), apply=args.action == "import")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
