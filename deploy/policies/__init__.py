from .base import PolicyAdapter, PolicyRegistry
from .lingbot import LingBotAdapter
from .pi05 import PI05_MODELS, PI05Adapter

PolicyRegistry.register(PI05Adapter())
PolicyRegistry.register(LingBotAdapter())
