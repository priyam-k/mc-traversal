"""Minecraft-style voxel environment.

    from env import MinecraftEnv
    env = MinecraftEnv(task="parkour")
"""

from .mc_env import AIR, DIAMOND, LAVA, STONE, MinecraftEnv
from .tasks import TASKS, Task

__all__ = ["MinecraftEnv", "TASKS", "Task", "AIR", "STONE", "DIAMOND", "LAVA"]
