#!/usr/bin/env python3
"""Summarize retained per-run JSON; reject missing or incorrect measurements."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def main(root: Path):
    rows = []
    for case in ('uniform', 'block_clustered', 'skewed_rows'):
        for n in (64, 128):
            medians = {}
            signature = None
            for mode in ('baseline', 'tma', 'tma_reduced'):
                values = []
                for i in (1, 2, 3):
                    path = root / f'{case}_{mode}_n{n}_r{i}.json'
                    data = json.loads(path.read_text(encoding='utf-8'))
                    if (not data['correctness']['passed'] or
                            data['correctness']['mismatches'] or
                            data['correctness']['nonfinite']):
                        raise ValueError(f'Unusable correctness result: {path}')
                    if data['shape']['N'] != n or data['timing']['contract'] != 'sparsene.kernel_only_post_conversion.v1':
                        raise ValueError(f'Unexpected timing contract or shape: {path}')
                    sample_signature = (
                        data['matrix_path'], tuple(data['shape'][key] for key in ('M', 'K', 'N', 'nnz')),
                        data['value_policy'], json.dumps(data['format'], sort_keys=True),
                        data['correctness']['atol'], data['correctness']['rtol'],
                        data['timing']['warmup'], data['timing']['repeat'],
                    )
                    if signature is None:
                        signature = sample_signature
                    elif sample_signature != signature:
                        raise ValueError(f'Incomparable measurement: {path}')
                    values.append(data['timing']['generated_ms'])
                medians[mode] = statistics.median(values)
            rows.append({'case': case, 'N': n, **{mode + '_ms': t for mode, t in medians.items()},
                         'reduced_vs_baseline_speedup': medians['baseline'] / medians['tma_reduced'],
                         'reduced_vs_tma_speedup': medians['tma'] / medians['tma_reduced']})
    with (root / 'summary.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results_dir', type=Path)
    main(parser.parse_args().results_dir)
