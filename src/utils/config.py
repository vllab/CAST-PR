import yaml


class Config(dict):
    """Nested dictionary with attribute access. Missing keys raise, so every setting must be in the YAML."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"Missing config key '{key}'.") from None

    def __setattr__(self, key, value):
        self[key] = value

    def to_dict(self) -> dict:
        return {k: v.to_dict() if isinstance(v, Config) else v for k, v in self.items()}


def _to_config(value):
    if isinstance(value, dict):
        return Config({k: _to_config(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_config(v) for v in value]
    return value


def load_config(path: str) -> Config:
    with open(path) as f:
        return _to_config(yaml.safe_load(f))


def save_config(config: Config, path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)
