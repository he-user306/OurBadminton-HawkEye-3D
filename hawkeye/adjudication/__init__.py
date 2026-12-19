"""首触识别、独立落点定位与界内外三态判定模块。"""
from .landing import (
    CHI2_95_FACTOR_2D,
    METHOD_EXTRAPOLATED_FALLBACK,
    METHOD_HOMOGRAPHY_FUSION,
    METHOD_NO_LANDING,
    METHOD_SINGLE_HOMOGRAPHY,
    VERDICT_IN,
    VERDICT_OUT,
    VERDICT_REVIEW,
    LandingConfig,
    LandingResult,
    estimate_landing_and_adjudicate,
)

__all__ = [
    "CHI2_95_FACTOR_2D",
    "METHOD_EXTRAPOLATED_FALLBACK",
    "METHOD_HOMOGRAPHY_FUSION",
    "METHOD_NO_LANDING",
    "METHOD_SINGLE_HOMOGRAPHY",
    "VERDICT_IN",
    "VERDICT_OUT",
    "VERDICT_REVIEW",
    "LandingConfig",
    "LandingResult",
    "estimate_landing_and_adjudicate",
]
