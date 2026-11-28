"""Conservative admission diagnostics for experimental Hopper packed-A TMA.

Hardware capability, host layout, NVIR schedule and launch ABI are independent
requirements.  A positive hardware check must not enable a production backend.
"""
from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TmaAdmissionReport:
    device: str
    candidate_bytes: int | None
    static_requirements: dict[str, bool]
    runtime_and_codegen_proofs: dict[str, bool]
    production_ready: bool
    current_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_packed_a_tma(plan: Mapping[str, Any], device: str) -> TmaAdmissionReport:
    """Report feasibility, never claiming unimplemented schedule/ABI proofs.

    Host dense tiles have a fixed physical extent; this alone does not prove
    base alignment, bounds, or equality of source and shared swizzle mappings.
    In particular, cp.async wait groups cannot synchronize TMA transactions.
    """
    m, k = plan.get('physical_blk_m'), plan.get('physical_blk_k')
    tile_bytes = m * k * 4 if type(m) is int and type(k) is int and m > 0 and k > 0 else None
    static = {
        'hopper_target': device in {'sm90', 'h100'},
        'supported_dense_packing': plan.get('packing_mode') in {
            'column_condensed_dense', 'active_fixed_blocks_dense',
            'sparse_row_column_condensed_dense',
        },
        'whole_tile_multiple_of_16_bytes': tile_bytes is not None and tile_bytes % 16 == 0,
    }
    # These fields must come from explicit host/NVIR proofs, not optimistic defaults.
    pending = {
        'device_base_and_tile_offset_alignment': False,
        'tile_bounds_and_offset_unit': False,
        'global_to_shared_physical_layout_equivalence': False,
        'tma_mbarrier_pipeline_and_reuse': False,
        'launch_abi_and_host_runner': False,
    }
    return TmaAdmissionReport(device, tile_bytes, static, pending, False,
                              'existing_cp_async_compatibility_backend')
