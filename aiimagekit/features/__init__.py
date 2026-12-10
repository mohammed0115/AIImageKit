"""Classical, deterministic image features with a fixed length (colour, texture, edges, HOG,
size), for training tabular models on images. Not imported by ``import aiimagekit``.

    from aiimagekit.features import extract_features

    values = extract_features(bgr)  # {"feat.color.l_mean": 0.53, ...}

Learned embeddings (pre-trained networks) are not part of this package.
"""

from .classical import (
    DEFAULT_FAMILIES,
    FEATURE_FAMILIES,
    HOG_SIDE,
    WORK_SIDE,
    FeatureFamily,
    check_families,
    extract_features,
    feature_names,
    feature_vector,
)

__all__ = [
    "DEFAULT_FAMILIES",
    "FEATURE_FAMILIES",
    "HOG_SIDE",
    "WORK_SIDE",
    "FeatureFamily",
    "check_families",
    "extract_features",
    "feature_names",
    "feature_vector",
]
