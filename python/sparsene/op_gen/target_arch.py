"""Device targets and implemented code-generation routes are separate facts.

The Hopper profile deliberately selects the existing SM80 instruction and host
ABI route.  SM90 hardware capabilities do not imply an implemented lowering.
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TargetProfile:
    name: str
    vendor: str
    device_arch: str
    compiler_arch: str
    backend_target: str
    available_hardware_features: tuple[str, ...]
    implemented_lowerings: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


_SM80 = TargetProfile('nvidia_sm80', 'nvidia', 'sm80', '80', 'sm80',
                      ('mma_sync', 'cp_async'), ('mma_sync', 'cp_async'))
_SM90 = TargetProfile('nvidia_sm90_compat', 'nvidia', 'sm90', '90', 'sm80',
                      ('mma_sync', 'cp_async', 'tma', 'wgmma'),
                      ('mma_sync', 'cp_async'))
_ALIASES = {'sm80': _SM80, 'sm_80': _SM80, '80': _SM80, 'a800': _SM80,
            'sm90': _SM90, 'sm_90': _SM90, '90': _SM90, 'h100': _SM90}


def resolve_target(name: str) -> TargetProfile:
    try:
        return _ALIASES[name.strip().lower()]
    except (AttributeError, KeyError):
        raise ValueError(f'Unsupported target {name!r}; available: sm80/a800, sm90/h100') from None


def require_lowering(profile: TargetProfile, feature: str) -> None:
    if feature not in profile.implemented_lowerings:
        raise ValueError(f'{feature!r} lowering is not implemented for {profile.name}')
