#!/usr/bin/env python3
"""Summarize Hopper diagnostic results while checking measurement provenance."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def main(path):
    rows = []
    for case in ('uniform', 'block_clustered', 'skewed_rows'):
        for n in (64, 512):
            series, signature = {}, None
            for mode in ('baseline', 'safe_serial_cp', 'tma'):
                samples = []
                for i in (1, 2, 3):
                    p = path / f'ablation_{case}_{mode}_n{n}_r{i}.json'
                    data = json.loads(p.read_text())
                    correct = data['correctness']
                    if not correct['passed'] or correct['mismatches'] or correct['nonfinite']:
                        raise ValueError(f'Incorrect result: {p}')
                    fingerprint = (data['matrix_path'], tuple(data['shape'].items()),
                                   data['value_policy'], json.dumps(data['format'], sort_keys=True),
                                   correct['atol'], correct['rtol'], data['timing']['warmup'],
                                   data['timing']['repeat'], data['timing']['contract'])
                    if signature is None:
                        signature = fingerprint
                    elif signature != fingerprint:
                        raise ValueError(f'Incomparable result: {p}')
                    if data['shape']['N'] != n or data['value_policy'] != 'matrix_market_values.v1':
                        raise ValueError(f'Unexpected N or value policy: {p}')
                    samples.append(data['timing']['generated_ms'])
                series[mode] = median(samples)
            rows.append({'case': case, 'N': n, **series,
                         'baseline_over_tma': series['baseline'] / series['tma'],
                         'safe_serial_over_tma': series['safe_serial_cp'] / series['tma']})
    with (path / 'ablation_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('result_dir', type=Path)
    main(parser.parse_args().result_dir)
