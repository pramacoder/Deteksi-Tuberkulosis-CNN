"""
Unified X-Ray Master Data Engineering & Pre-EDA Audit Package.
Supports Groups A (Multi-Disease Lung), B (Segmentation/Localization),
C (Large-Scale Multi-Label Thoracic), and D (Orthopedic Bone X-Ray).
"""

from .registry import MASTER_REGISTRY, get_datasets_by_group, get_dataset_by_id, OVERLAP_MATRIX

__all__ = [
    "MASTER_REGISTRY",
    "get_datasets_by_group",
    "get_dataset_by_id",
    "OVERLAP_MATRIX",
]
