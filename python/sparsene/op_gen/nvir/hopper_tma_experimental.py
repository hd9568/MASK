"""Experimental NVIR TMA stage with an explicitly checked shared-tile lifetime.

This isolated lowering is not registered with the production pipeline.  It
supports one aligned contiguous A tile, one consumer, and a single shared slot.
"""
from .nvop import NvOp, NvOpImpl, NvOpType
from dataclasses import dataclass


@dataclass(frozen=True)
class ContiguousTmaContract:
    """Facts proven by the caller for one bulk copy, not device properties."""
    target: str
    transfer_bytes: int
    source_alignment: int
    shared_alignment: int
    contiguous: bool
    fully_in_bounds: bool
    cta_threads: int
    independent_shared_slot: bool


def validate_copy_contract(contract: ContiguousTmaContract):
    if contract.target not in {'sm90', 'h100'}:
        raise ValueError('experimental TMA requires an explicitly selected Hopper target')
    if contract.transfer_bytes <= 0 or contract.transfer_bytes % 16:
        raise ValueError('TMA copy size must be a positive multiple of 16 bytes')
    if (contract.source_alignment < 16 or contract.source_alignment % 16 or
            contract.shared_alignment < 16 or contract.shared_alignment % 16):
        raise ValueError('TMA source and destination need proven 16-byte alignment')
    if not contract.contiguous or not contract.fully_in_bounds:
        raise ValueError('TMA requires a proven contiguous in-bounds source tile')
    if contract.cta_threads != 128 or not contract.independent_shared_slot:
        raise ValueError('probe supports only its 128-thread single-slot synchronization ABI')


class HopperTmaStageOp(NvOp):
    def __init__(self, action: str):
        if action not in {'copy', 'wait', 'consume', 'release'}:
            raise ValueError(f'unknown TMA stage action: {action}')
        super().__init__('hopper_tma_' + action, [], [], NvOpImpl(''),
                         op_type=NvOpType.OTHERS, action=action,
                         experimental=True, shared_slot='tile')


def validate_stage(ops):
    expected = ('copy', 'wait', 'consume', 'release')
    actual = tuple(op.attrs.get('action') for op in ops)
    if actual != expected or any(not isinstance(op, HopperTmaStageOp) for op in ops):
        raise ValueError('single shared TMA tile requires copy, wait, consume, release in order')


def emit_stage(ops, *, output_stride='COLS'):
    validate_stage(ops)
    if output_stride not in {'COLS', 'n'}:
        raise ValueError('unsupported output stride binding')
    snippets = {
        'copy': '''if (tid==0) {
  cuda::memcpy_async(tile,a+tile_id*RM*RK,
                     cuda::aligned_size_t<16>(sizeof(tile)),barrier);
}''',
        'wait': '''auto token=barrier.arrive();
barrier.wait(std::move(token));''',
        'consume': '''for (int k=0;k<RK;++k) {
  const int source_col=indices[tile_id*RK+k];
  const float av=tile[row*RK+k];
  for(int j=0;j<4;++j) acc[j]+=av*b[source_col*COLS+col_base+first_col+j];
}''',
        'release': '__syncthreads();',
    }
    source = '\n'.join(snippets[op.attrs['action']] for op in ops).replace('COLS', output_stride)
    if output_stride == 'n':
        source = source.replace('acc[j]+=', 'if (col_base+first_col+j<n) acc[j]+=')
    return source


def default_stage():
    return [HopperTmaStageOp(x) for x in ('copy', 'wait', 'consume', 'release')]
