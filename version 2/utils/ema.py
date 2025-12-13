import copy
from typing import Dict, Optional

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, device: Optional[torch.device] = None):
        self.ema: nn.Module = copy.deepcopy(model).eval()
        self.decay = decay
        self.device = device
        if self.device is not None:
            self.ema.to(self.device)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._backup_state: Optional[Dict[str, torch.Tensor]] = None

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            msd = model.state_dict()
            for k, ema_v in self.ema.state_dict().items():
                model_v = msd[k].detach()
                if self.device is not None:
                    model_v = model_v.to(ema_v.device)
                ema_v.copy_(ema_v * self.decay + (1.0 - self.decay) * model_v)

    def apply_to(self, model: nn.Module) -> None:
        if self._backup_state is not None:
            return
        self._backup_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        model.load_state_dict(self.ema.state_dict(), strict=True)

    def restore(self, model: nn.Module) -> None:
        if self._backup_state is None:
            return
        model.load_state_dict(self._backup_state, strict=True)
        self._backup_state = None

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.ema.state_dict()

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.ema.load_state_dict(state, strict=True)
