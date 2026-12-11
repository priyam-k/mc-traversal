"""A policy network that reads the block grid through small 3D filters before its dense layers.

The plain network gives every grid cell weights of its own, so what it learns about a block in one cell
says nothing about a block in the next. Here the same 3x3x3 filters are slid over the whole grid: a
pattern (a block with air above it, the end of a platform, a lone block) is learned once and found
wherever it is. Where it was found is kept, because where a block is matters: the filters' output has
one set of values per cell, and the dense layers after it read those together with the 25 head values.

    PPO("MlpPolicy", env, policy_kwargs={"features_extractor_class": GridConv, ...})
"""

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from env.mc_env import HEAD_SIZE


class GridConv(BaseFeaturesExtractor):
    """grid_shape  the grid's size as (ahead, levels, sideways), as the observation is laid out
    channels    3x3x3 filters: each reads a cell and the 26 around it
    out         values kept per cell, after two more layers that work on one cell's filter outputs at a time

    One layer of 3x3x3 filters, not two: a second one triples the time of a training step on a CPU
    (83 ms against 35 ms on a batch of 1024; the plain network takes 2 ms)."""

    def __init__(self, observation_space, grid_shape=(7, 6, 11), channels=16, out=4):
        cells = int(np.prod(grid_shape))
        self.grid_shape = tuple(grid_shape)
        self.layers = (observation_space.shape[0] - HEAD_SIZE) // cells      # 1, or 2 with lava in a grid of its own
        super().__init__(observation_space, HEAD_SIZE + out * cells)
        self.conv = nn.Sequential(                           # outside the grid counts as air (zero padding)
            nn.Conv3d(self.layers, channels, 3, padding=1), nn.ReLU(),
            nn.Conv3d(channels, channels, 1), nn.ReLU(),
            nn.Conv3d(channels, out, 1), nn.ReLU())

    def forward(self, obs):
        grid = obs[:, HEAD_SIZE:].reshape(-1, self.layers, *self.grid_shape)
        return torch.cat([obs[:, :HEAD_SIZE], self.conv(grid).flatten(1)], dim=1)
