"""Saving and loading CIS-MACE weights.

A weights file is a ``torch.save`` dict: ``format`` ("cis-mace"), ``version``, ``config`` (architecture), ``constants``
(normalisation constants of the training data), ``state_dict`` (MACE blocks in the e3nn layout) and ``metadata``.
"""
import hashlib
import os
from pathlib import Path

import torch

from .encoder import cueq_available
from .model import CISMACE

FORMAT, VERSION = "cis-mace", 1
WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"                 # the repository's weights/ (editable install)
PRETRAINED = {                                                                 # name → (file, sha256)
    "cis-mace-paper-s0": ("cis-mace-paper-s0.pt", "8a4e6e212e44782ad88364d7520e19ae5b9a8d848ca4ead56324ee4f0660262f"),
    "cis-mace-paper-s1": ("cis-mace-paper-s1.pt", "b4209502eae05e8a742db385858cab9194e4c7ffa20e4c41b6d88e2990648847"),
    "cis-mace-paper-s2": ("cis-mace-paper-s2.pt", "ddcfcc2fef70418332f483a08e63c259e08d933fdb9e68b3b760f05155b08b08"),
    "cis-mace-paper-noneq-s0": ("cis-mace-paper-noneq-s0.pt", "45be71af476c09b661e65c1da1a5e658b11b8b973270c3a962363fcd72801ef6"),
    "cis-mace-paper-noneq-s1": ("cis-mace-paper-noneq-s1.pt", "d6075cd42b977785adcb00fb43bb67a8cbf865a5822815a8d3993aa973d8b34c"),
    "cis-mace-paper-noneq-s2": ("cis-mace-paper-noneq-s2.pt", "e91d72ca1867f3db5fc1db6c013f13d6a61920fdffc161f307c8b3ff019f90f7"),
}
DEFAULT_MODEL = "cis-mace-paper-s0"
S0_MACE = {                                                                    # S0-only MACE models of the paper (mace-torch format)
    "mace-s0-paper": ("mace-s0-paper.model", "8986fe2ceaa4c911102f08cf48f406eb95c9e37428e8487e77275f96ad7e097d"),
    "mace-s0-paper-noneq": ("mace-s0-paper-noneq.model", "df263af0e947ad84f294a1830e626d901cb92420c59e19728c6f8e119419a5a9"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(name_or_path, registry=None):
    """A path, or a name of ``PRETRAINED`` (or ``S0_MACE``) looked up in $CISMACE_WEIGHTS and the repository's weights/ directory."""
    registry = PRETRAINED if registry is None else registry
    p = Path(name_or_path)
    if p.suffix in (".pt", ".model") and p.exists():
        return p
    if name_or_path not in registry:
        raise FileNotFoundError(f"{name_or_path}: not a file and not one of {sorted(registry)}")
    fname, digest = registry[name_or_path]
    for d in [os.environ.get("CISMACE_WEIGHTS"), WEIGHTS_DIR]:
        if d and (Path(d) / fname).exists():
            path = Path(d) / fname
            if digest and sha256(path) != digest:
                raise RuntimeError(f"{path}: sha256 does not match the released weights")
            return path
    raise FileNotFoundError(f"{fname} not found in $CISMACE_WEIGHTS or {WEIGHTS_DIR}")


def save_model(model, path, metadata=None):
    """Save a model built with cueq=False (e3nn layout)."""
    if model.encoder.cueq:
        model = to_e3nn(model)
    torch.save(dict(format=FORMAT, version=VERSION, config=model.config, constants=model.constants,
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, metadata=metadata or {}), path)


def _mace_transfer(direction, src, tgt):
    if direction == "e3nn_to_cueq":
        from mace.cli.convert_e3nn_cueq import transfer_weights
    else:
        from mace.cli.convert_cueq_e3nn import transfer_weights
    n_layers = src.config["n_layers"]
    transfer_weights(src.encoder.mace, tgt.encoder.mace, num_product_irreps=1, correlation=3, num_layers=n_layers,
                     use_reduced_cg=True, keep_last_layer_irreps=True)
    rest = {k: v for k, v in src.state_dict().items() if not k.startswith("encoder.mace.")}
    missing = tgt.load_state_dict(rest, strict=False)
    assert not missing.unexpected_keys and all(k.startswith("encoder.mace.") for k in missing.missing_keys), missing


def _rebuild(model, cueq, device):
    new = CISMACE(**model.config, cueq=cueq, **model.constants).to(device)
    _mace_transfer("e3nn_to_cueq" if cueq else "cueq_to_e3nn", model, new)
    return new


def to_e3nn(model):
    return _rebuild(model, False, next(model.parameters()).device)


def to_cueq(model):
    return _rebuild(model, True, next(model.parameters()).device)


def load_model(name_or_path=DEFAULT_MODEL, device=None, cueq="auto", eval_mode=True):
    """Load released or saved weights. device: default CUDA if available. cueq: "auto" uses cuEquivariance on CUDA when it is
    installed, True requires it, False uses e3nn (CPU or GPU). Returns the model in eval mode with frozen parameters."""
    path = resolve(name_or_path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path} is not a CIS-MACE weights file")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CISMACE(**ck["config"], cueq=False, **ck["constants"])
    model.load_state_dict(ck["state_dict"])
    model = model.to(device)
    use_cueq = cueq is True or (cueq == "auto" and device.type == "cuda" and cueq_available())
    if use_cueq:
        model = to_cueq(model)
    model.metadata = ck.get("metadata", {})
    if eval_mode:
        model = model.eval().requires_grad_(False)
    return model


def load_s0_mace(name_or_path="mace-s0-paper-noneq", device=None, default_dtype="float64"):
    """The S0-only MACE of the paper as an ASE calculator (``mace.calculators.MACECalculator``), for ``CISMACECalculator(s0_calculator=…)``.
    float64 by default: total energies of ~10⁴ eV lose ~10⁻³ eV in float32."""
    from mace.calculators import MACECalculator
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return MACECalculator(model_paths=str(resolve(name_or_path, S0_MACE)), device=str(device), default_dtype=default_dtype)
