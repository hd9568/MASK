import pytest
from dataclasses import replace
from sparsene.op_gen.nvir.hopper_tma_experimental import (HopperTmaStageOp, default_stage, emit_stage, ContiguousTmaContract, validate_copy_contract)
from sparsene.op_gen.nvir.nvop import NvOp


def test_nvir_stage_has_barrier_and_release():
    stage = default_stage()
    assert all(isinstance(op, NvOp) for op in stage)
    source = emit_stage(stage)
    assert source.index('cuda::memcpy_async') < source.index('barrier.wait')
    assert source.index('barrier.wait') < source.index('indices[') < source.index('__syncthreads')
    assert 'if (col_base+first_col+j<n)' in emit_stage(stage, output_stride='n')


@pytest.mark.parametrize('actions', [
    ('copy', 'consume', 'wait', 'release'),
    ('copy', 'wait', 'consume'),
    ('copy', 'wait', 'release', 'consume'),
])
def test_invalid_lifetime_rejected(actions):
    with pytest.raises(ValueError):
        emit_stage([HopperTmaStageOp(a) for a in actions])


@pytest.mark.parametrize('changes', [
    {'target': 'sm80'}, {'transfer_bytes': 510}, {'source_alignment': 4},
    {'shared_alignment': 8}, {'contiguous': False}, {'fully_in_bounds': False},
    {'cta_threads': 32}, {'independent_shared_slot': False},
])
def test_unsafe_copy_contract_rejected(changes):
    base = ContiguousTmaContract('sm90', 512, 16, 16, True, True, 128, True)
    validate_copy_contract(base)
    with pytest.raises(ValueError):
        validate_copy_contract(replace(base, **changes))


def test_production_pipeline_rejects_experimental_tma_before_codegen(tmp_path):
    from sparsene.op_gen.nvir.nvop import NvOpProgram, MetaNvOp, NvOpSequence
    from sparsene.op_gen.nvir.compiler_driver import apply_software_pipeline_and_codegen
    program = NvOpProgram('guard', {})
    program.append_op(MetaNvOp('nested', NvOpSequence(HopperTmaStageOp('copy'))))
    path = tmp_path / 'kernel.inc'
    with pytest.raises(ValueError, match='not supported by the production pipeline'):
        apply_software_pipeline_and_codegen(program, path)
    assert not path.exists()


def test_generated_tma_tile_reuse_is_ordered():
    """The shared tile cannot be reused until async and generic proxies agree."""
    from types import SimpleNamespace
    from sparsene.op_gen.nvir.compiler_driver import _sr_bcrs_synchronous_tma_val_impl

    op = SimpleNamespace(inputs=[SimpleNamespace(name='src')],
                         outputs=[SimpleNamespace(name='dst')])
    source = _sr_bcrs_synchronous_tma_val_impl(op).nv_src()
    fence = source.index('cuda::ptx::fence_proxy_async')
    copy = source.index('cuda::memcpy_async')
    wait = source.index('tma_barrier.wait')
    assert fence < copy < wait
    assert source.index('__syncthreads_count(1)', wait) > wait
