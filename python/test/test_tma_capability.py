from sparsene.op_gen.nvir.tma_capability import inspect_packed_a_tma


def test_hopper_static_candidate_never_enables_unproven_tma():
    plan = {'physical_blk_m': 16, 'physical_blk_k': 8,
            'packing_mode': 'column_condensed_dense'}
    report = inspect_packed_a_tma(plan, 'sm90').to_dict()
    assert report['candidate_bytes'] == 512
    assert all(report['static_requirements'].values())
    assert not any(report['runtime_and_codegen_proofs'].values())
    assert not report['production_ready']
    assert report['current_path'] == 'existing_cp_async_compatibility_backend'


def test_sparse_or_invalid_tile_does_not_claim_static_eligibility():
    report = inspect_packed_a_tma({'physical_blk_m': 1, 'physical_blk_k': 3,
                                   'packing_mode': 'column_condensed'}, 'sm80')
    assert report.candidate_bytes == 12
    assert not any(report.static_requirements.values())
    assert not report.production_ready
