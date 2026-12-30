"""Load the architecture and parameters used in the archived experiment."""

import torch

from model.esm_encoder import CachedESMEncoder
from model.legacy_pocketcat import KcatModel as LegacyKcatModel
from model.pocketcat import KcatModel


def load_model(checkpoint, config, device):
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    saved = payload["config"] if "config" in payload else payload["hyper_parameters"]["config"]
    task = config["task"]
    if saved.get("task", "kcat") != task:
        raise ValueError(f"Checkpoint task does not match {task}: {checkpoint}")
    if saved["data"]["max_substrate_atoms"] != config["data"]["max_substrate_atoms"]:
        raise ValueError(f"Graph padding differs from the checkpoint: {checkpoint}")
    options = saved["model"]
    encoder = CachedESMEncoder(
        model_name=options["esm"],
        hidden_dim=options["hidden_dim"],
        dropout=options.get("dropout", 0.1),
        unfreeze_layers=options.get("unfreeze_layers", 0),
        freeze_esm_layers=options.get("freeze_esm_layers", True),
    )
    architecture = LegacyKcatModel if "tasks" not in saved else KcatModel
    model = architecture(config=saved, sequence_encoder=encoder)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()
