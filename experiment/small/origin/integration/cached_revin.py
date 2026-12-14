"""RevIN for pretraining cache rows that have no visible complete patch."""
import torch

from moment.models.layers.revin import RevIN


class CachedRevIN(RevIN):
    def _get_statistics(self, x, mask=None):
        super()._get_statistics(x, mask)
        if mask is not None:
            visible = mask.bool().any(dim=-1).view(-1, 1, 1)
            self.mean = torch.where(visible, self.mean, 0.0)
            self.stdev = torch.where(visible, self.stdev, 1.0)
