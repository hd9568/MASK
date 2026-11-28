#!/usr/bin/env python3
"""Generate reproducible sparse structures for the custom-format runner.

That runner currently replaces Matrix Market values with deterministic test
values; this generator exercises structure, not arbitrary input-value ranges.
"""
import argparse
import json
import random
from pathlib import Path


def generate(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    cases = [('uniform', 4096, 8192), ('block_clustered', 4096, 8192),
             ('skewed_rows', 8192, 16384)]
    results = []
    for case, m, k in cases:
        rng = random.Random(20261121)
        entries = root / (case + '.entries')
        counts = []
        with entries.open('w', encoding='ascii') as out:
            for row in range(m):
                if case == 'uniform':
                    cols = sorted(rng.sample(range(k), 128))
                elif case == 'block_clustered':
                    # Rows in a 16-row window share their 16-column regions.
                    brng = random.Random(20261121 + row // 16)
                    blocks = brng.sample(range(k // 16), 12)
                    cols = sorted(b * 16 + j for b in blocks
                                  for j in range(16) if rng.random() < 0.65)
                else:
                    nnz = 1024 if row % 32 == 0 else 8
                    cols = sorted(rng.sample(range(k), nnz))
                counts.append(len(cols))
                for col in cols:
                    value = rng.choice((-1, 1)) * (rng.randrange(1, 1001) / 1000)
                    out.write(f'{row + 1} {col + 1} {value:.3f}\n')
        path = root / (case + '.mtx')
        with path.open('w', encoding='ascii') as out, entries.open('r', encoding='ascii') as data:
            out.write('%%MatrixMarket matrix coordinate real general\n')
            out.write(f'{m} {k} {sum(counts)}\n')
            for line in data:
                out.write(line)
        entries.unlink()
        results.append({'name': case, 'm': m, 'k': k, 'nnz': sum(counts),
                        'row_nnz_min': min(counts), 'row_nnz_max': max(counts),
                        'seed': 20261121, 'path': str(path),
                        'runner_value_policy': 'deterministic_structural_values_1_to_5.v1'})
    (root / 'matrix_manifest.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output_dir', type=Path)
    generate(parser.parse_args().output_dir)
