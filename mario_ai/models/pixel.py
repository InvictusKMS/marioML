"""Button policy. The only observation is a stack of four grayscale images."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

BUTTONS = ("right", "y", "b")
SIZE = 84
STACK = 4
MAPS = 8
GRID = 7
HIDDEN = 12
DEMO_WEIGHTS = Path(__file__).with_name("robot.npz")


class PixelCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(STACK, 8, kernel_size=6, stride=4, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, MAPS, kernel_size=5, stride=3, padding=1),
            nn.ReLU(),
        )
        self.hidden = nn.Linear(MAPS * GRID * GRID, HIDDEN)
        self.buttons = nn.Linear(HIDDEN, len(BUTTONS))

    def trace(self, pixels: torch.Tensor):
        """Return actual activations from one forward pass, including raw logits."""
        maps = self.encoder(pixels.float() / 255)
        hidden = torch.tanh(self.hidden(maps.flatten(1)))
        return maps, hidden, self.buttons(hidden)

    def forward(self, pixels: torch.Tensor):
        return self.trace(pixels)[-1]

    def save(self, path: Path):
        np.savez_compressed(
            path, **{k: v.numpy() for k, v in self.state_dict().items()}
        )

    @classmethod
    def load(cls, path: Path = DEMO_WEIGHTS):
        model = cls()
        with np.load(path, allow_pickle=False) as data:
            model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
        return model.eval()
