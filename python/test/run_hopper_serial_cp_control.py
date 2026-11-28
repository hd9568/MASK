#!/usr/bin/env python3
"""Diagnostic-only serial cp.async schedule for H100 pipeline ablation.

This changes the pipeline plan in this process only.  It is not a production
backend or a synchronization-equivalent TMA implementation; the generated
kernel still uses the baseline cp.async operations and synchronization.
"""
import os
from sparsene.op_gen.nvir import compiler_driver
import run_custom_format_e2e


def main():
    original_plan = compiler_driver.PipelinePlan

    def serial_plan(stages, shifts):
        print(f"[diagnostic-only] forcing zero stage shifts (original={shifts})")
        return original_plan(stages, [0] * len(shifts))

    compiler_driver.PipelinePlan = serial_plan
    if os.environ.get('SPARSEKG_DIAGNOSTIC_CP_SAFE_SYNC') == '1':
        original_fusion = compiler_driver._apply_sr_bcrs_fusion

        def guarded_fusion(program, loop):
            original_fusion(program, loop)
            for name in ('G2sMatrixBLoadOp', 'S2rAValLoadOp', 'S2rBValLoadOp'):
                op = compiler_driver._find_leaf_op_by_name(program, name)
                if op is None:
                    raise RuntimeError(f'missing required diagnostic operation: {name}')
                op.impl = compiler_driver.NvOpImpl('__syncthreads_count(1);\n' + op.impl.nv_src())
            print('[diagnostic-only] cp.async control uses explicit CTA read barriers')

        compiler_driver._apply_sr_bcrs_fusion = guarded_fusion
    run_custom_format_e2e.main()


if __name__ == '__main__':
    main()
