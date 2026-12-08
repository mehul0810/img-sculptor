"""Quality profile configurations and resource budgets."""

from __future__ import annotations

from dataclasses import dataclass
from img_sculptor.core.schemas import QualityProfile


@dataclass(frozen=True)
class ProfileBudget:
    radial_segments: int
    vertical_subdivisions: int
    texture_size: int
    render_resolution: tuple[int, int]
    max_refinement_iters: int


PROFILE_BUDGETS: dict[QualityProfile, ProfileBudget] = {
    QualityProfile.DRAFT: ProfileBudget(
        radial_segments=20,
        vertical_subdivisions=1,
        texture_size=256,
        render_resolution=(384, 512),
        max_refinement_iters=1,
    ),
    QualityProfile.BALANCED: ProfileBudget(
        radial_segments=28,
        vertical_subdivisions=2,
        texture_size=512,
        render_resolution=(512, 640),
        max_refinement_iters=2,
    ),
    QualityProfile.HIGH: ProfileBudget(
        radial_segments=36,
        vertical_subdivisions=2,
        texture_size=1024,
        render_resolution=(768, 960),
        max_refinement_iters=3,
    ),
    QualityProfile.ULTRA: ProfileBudget(
        radial_segments=48,
        vertical_subdivisions=3,
        texture_size=1024,
        render_resolution=(1024, 1280),
        max_refinement_iters=4,
    ),
    QualityProfile.PRODUCTION: ProfileBudget(
        radial_segments=56,
        vertical_subdivisions=3,
        texture_size=2048,
        render_resolution=(1024, 1280),
        max_refinement_iters=5,
    ),
}


def get_budget(profile: QualityProfile) -> ProfileBudget:
    return PROFILE_BUDGETS[profile]
