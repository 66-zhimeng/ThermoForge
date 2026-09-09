"""Operator replay; creates new records and never rewrites old experiments."""
import argparse
import json
from pathlib import Path
from thermoforge_research.boundary_retest import retest_fan, write_retest_report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory')
    parser.add_argument('evidence_directory')
    args = parser.parse_args()
    evidence = Path(args.evidence_directory)
    evidence.mkdir(parents=True, exist_ok=True)
    records = []
    for track in ('candidate-1', 'candidate-2'):
        path, record = retest_fan(args.run_directory, track, 'EXP-0002')
        with (evidence/(record['id']+'-'+track+'.json')).open('x', encoding='utf-8') as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(path)
        print(json.dumps(record['result']['diagnostics']['validate']['metrics']))
        records.append(record)
    write_retest_report(records, evidence, records[0]['id']+'-report')
