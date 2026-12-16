"""Policy launch and validation contracts, independent of the model runtime."""
from typing import Protocol


class PolicyAdapter(Protocol):
    model_names: tuple[str, ...]

    def default_options(self) -> dict: ...
    def resolve_options(self, data, variables, env, overridden) -> None: ...
    def validate(self, policy, trajectory=None) -> None: ...
    def serve_overrides(self, policy) -> tuple[dict, dict]: ...


class PolicyRegistry:
    _adapters: dict[str, PolicyAdapter] = {}

    @classmethod
    def register(cls, adapter: PolicyAdapter):
        for name in adapter.model_names:
            cls._adapters[name] = adapter

    @classmethod
    def get(cls, name):
        if name not in cls._adapters:
            raise ValueError(f'Unknown policy model: {name}')
        return cls._adapters[name]


class ModelOptions:
    def default_options(self):
        return {}

    def resolve_options(self, data, variables, env, overridden):
        return None

    def serve_overrides(self, policy):
        options, env = {}, {}
        if policy.statistics:
            options['inference.dataset.norm_stats'] = policy.statistics
        return options, env
