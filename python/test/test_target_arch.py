import pytest
from sparsene.op_gen.target_arch import require_lowering, resolve_target
from sparsene.op_gen.backend_registry import select_backend
from sparsene.formats.custom.loader import load_custom_format


def test_hopper_device_does_not_claim_hopper_lowering():
    hopper = resolve_target('h100')
    assert hopper.device_arch == 'sm90' and hopper.compiler_arch == '90'
    assert hopper.backend_target == 'sm80'
    assert 'tma' in hopper.available_hardware_features
    assert 'tma' not in hopper.implemented_lowerings
    with pytest.raises(ValueError):
        require_lowering(hopper, 'tma')
    with pytest.raises(ValueError):
        require_lowering(hopper, 'wgmma')


def test_unimplemented_target_fails_closed():
    with pytest.raises(ValueError):
        resolve_target('dcu')


def test_hopper_compat_preserves_existing_backend_plan():
    spec, _, _ = load_custom_format('ddi')
    assert select_backend(spec, target='h100') == select_backend(spec, target='sm80')


def test_summary_retains_inner_k_columns(tmp_path):
    import csv
    import json
    from run_custom_format_e2e import write_summary
    (tmp_path / 'run_manifest.json').write_text(json.dumps({'datasets': ['x']}))
    result = {'dataset': 'x', 'shape': {'M': 1, 'K': 2, 'N': 3, 'nnz': 1},
              'format': {'blk_k': 8, 'logical_blk_k': 8,
                         'logical_inner_blk_k': 4, 'physical_blk_k': 8},
              'timing': {'generated_ms': 1, 'cusparse_ms': 2, 'speedup_vs_cusparse': 2},
              'correctness': {'passed': True, 'mismatches': 0, 'relative_l2_error': 0}}
    write_summary(tmp_path, [result])
    with (tmp_path / 'operator_e2e_summary.csv').open(newline='') as f:
        row = next(csv.DictReader(f))
    assert row['logical_inner_blk_k'] == '4'
