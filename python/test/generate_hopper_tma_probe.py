"""Generate an isolated CUDA probe from an experimental NVIR TMA stage."""
import argparse
from pathlib import Path
from sparsene.op_gen.nvir.hopper_tma_experimental import (
    ContiguousTmaContract, default_stage, emit_stage, validate_copy_contract,
)

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--variable', action='store_true')
args = parser.parse_args()
validate_copy_contract(ContiguousTmaContract('sm90', 16*8*4, 16, 16, True, True, 128, True))
template = Path(__file__).with_name('hopper_tma_variable_probe.cu' if args.variable else 'hopper_tma_sparse_probe.cu').read_text()
start = '    // SPARSENE_EXPERIMENTAL_TMA_BEGIN'
end = '    // SPARSENE_EXPERIMENTAL_TMA_END'
assert template.count(start) == template.count(end) == 1
prefix, rest = template.split(start)
_, suffix = rest.split(end)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(prefix + start + '\n' + emit_stage(default_stage(), output_stride='n' if args.variable else 'COLS') + '\n' + end + suffix)
print('generated experimental NVIR TMA stage:', args.output)
