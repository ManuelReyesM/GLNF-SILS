"""PROMETHEE II, GLNF sorting and SILS quality assessment."""

from .glnf import GLNF, GLNFResult, GLNFSorter
from .preference import pref_func, preference
from .promethee import FlowResult, Promethee
from .sils import SILSResult, analyze_sorting_quality, compute_sils

__version__ = "0.1.0"

__all__ = [
    "FlowResult",
    "GLNF",
    "GLNFResult",
    "GLNFSorter",
    "Promethee",
    "SILSResult",
    "analyze_sorting_quality",
    "compute_sils",
    "pref_func",
    "preference",
]
