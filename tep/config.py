"""YAML config with `key.sub=value` command-line overrides."""
import yaml


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse(val)
    return cfg


def _parse(val):
    """YAML-parse a CLI value; also accept numbers like 1e-3 that YAML 1.1 reads as strings."""
    v = yaml.safe_load(val)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v
