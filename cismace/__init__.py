"""CIS-MACE: excited states of organic molecules from a learned effective Fock matrix and configuration interaction singles."""
from .graph import Graph, build_graph, graph_from_molecules
from .model import CISMACE
from .predict import oscillator_strength, predict
from .pretrained import PRETRAINED, S0_MACE, load_model, load_s0_mace, save_model

__version__ = "0.1.0"

__all__ = ["CISMACE", "Graph", "build_graph", "graph_from_molecules", "load_model", "save_model", "predict", "oscillator_strength",
           "PRETRAINED", "S0_MACE", "load_s0_mace", "CISMACECalculator", "__version__"]


def __getattr__(name):                                                         # ASE is optional
    if name == "CISMACECalculator":
        from .calculator import CISMACECalculator
        return CISMACECalculator
    raise AttributeError(name)
