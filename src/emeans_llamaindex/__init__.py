"""e-means (k-means) near-duplicate removal and diversity reranking for LlamaIndex.

Importing this package never imports faiss, torch or emeans-rocm: the clustering backend
(emeans-core) loads on first use.
"""

from emeans_llamaindex.dedup import DedupReport, DuplicateDrop, EMeansDedupTransformation, ReferenceVectors
from emeans_llamaindex.diversity import EMeansDiversityPostprocessor

__version__ = "0.1.1"

__all__ = [
    "DedupReport",
    "DuplicateDrop",
    "EMeansDedupTransformation",
    "EMeansDiversityPostprocessor",
    "ReferenceVectors",
    "__version__",
]
