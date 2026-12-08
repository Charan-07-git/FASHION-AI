"""Dataset loaders for the fashion retrieval pipeline."""
from src.datasets.deepfashion2 import DeepFashion2Dataset, load_deepfashion2_metadata
from src.datasets.fashioniq import FashionIQDataset, load_fashioniq_metadata
from src.datasets.polyvore import PolyvoreDataset, load_polyvore_metadata

__all__ = [
    "DeepFashion2Dataset", "load_deepfashion2_metadata",
    "FashionIQDataset", "load_fashioniq_metadata",
    "PolyvoreDataset", "load_polyvore_metadata",
]
