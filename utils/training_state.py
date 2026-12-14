"""Epoch-boundary state for the standard LogiCo trainer (separate from inference files)."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_state(path, model, optimizer, scheduler, epoch, best, identity):
    # The encoder is frozen and training uses precomputed features.
    branches = {name: module.state_dict() for name, module in model.named_children()
                if name in ("CRN", "SRN", "SMD")}
    generator, keys, pos, has_gauss, cached = np.random.get_state()
    state = dict(identity=identity, epoch=epoch, best=best, branches=branches,
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 python=random.getstate(), numpy=(generator, keys.tolist(), pos, has_gauss, cached),
                 cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state_all())
    temp = Path(path).with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def restore_state(path, model, optimizer, scheduler, identity):
    # Only resume locally produced, trusted training states (scheduler contains NumPy arrays).
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity or len(state["gpu"]) != torch.cuda.device_count():
        raise ValueError("Training configuration, sample order or device count changed")
    for name, weights in state["branches"].items():
        getattr(model, name).load_state_dict(weights)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["gpu"])
    return state["epoch"], state["best"]
