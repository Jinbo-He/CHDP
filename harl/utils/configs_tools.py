"""Configuration loading, merging, and serialization utilities."""
import copy
import json
import os
import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def get_defaults_yaml_args(algo: str, env: str, act_dim: int = None):
    """Load base algorithm YAML and apply environment-specific overrides."""
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    algo_cfg_path = os.path.join(base_path, "configs", "algos_cfgs", f"{algo.lower()}.yaml")
    env_cfg_path = os.path.join(base_path, "configs", "envs_cfgs", f"{env}.yaml")

    with open(algo_cfg_path, "r", encoding="utf-8") as f:
        algo_args = yaml.safe_load(f)
    with open(env_cfg_path, "r", encoding="utf-8") as f:
        raw_env_cfg = yaml.safe_load(f) or {}

    # Apply environment-level overrides onto base algo config
    algo_args = deep_merge(algo_args, raw_env_cfg.get("overrides"))

    # Apply hard_move act_dim-specific overrides if defined
    resolved_act_dim = act_dim if act_dim is not None else raw_env_cfg.get("act_dim")
    act_dim_overrides = raw_env_cfg.get("act_dim_overrides") or {}
    if resolved_act_dim is not None and resolved_act_dim in act_dim_overrides:
        algo_args = deep_merge(algo_args, act_dim_overrides[resolved_act_dim])

    env_args = {
        k: v
        for k, v in raw_env_cfg.items()
        if k not in ("overrides", "act_dim_overrides")
    }
    if resolved_act_dim is not None:
        env_args["act_dim"] = int(resolved_act_dim)

    return algo_args, env_args


def update_args(unparsed_dict: dict, *arg_dicts) -> None:
    """Recursively update nested config dicts with flat CLI overrides."""

    def _update(src: dict, dst: dict) -> None:
        for k, v in dst.items():
            if isinstance(v, dict):
                _update(src, v)
            elif k in src:
                dst[k] = src[k]

    for dst in arg_dicts:
        _update(unparsed_dict, dst)


def get_task_name(env: str, env_args: dict) -> str:
    """Return a clean task identifier for logging and result directories."""
    if env == "hard_move":
        return f"hard_move_{env_args.get('act_dim', 8)}"
    return str(env_args.get("scenario", env))


def _is_json_serializable(value) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


def convert_json(obj):
    """Convert arbitrary Python objects into JSON-serializable structures."""
    if _is_json_serializable(obj):
        return obj
    if isinstance(obj, dict):
        return {str(k): convert_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_json(x) for x in obj]
    if hasattr(obj, "__name__") and "lambda" not in obj.__name__:
        return obj.__name__
    if hasattr(obj, "__dict__") and obj.__dict__:
        return {str(obj): {str(k): convert_json(v) for k, v in obj.__dict__.items()}}
    return str(obj)


def save_config(args: dict, algo_args: dict, env_args: dict, run_dir: str) -> None:
    """Persist full experiment configuration to `<run_dir>/config.json`."""
    config = {"main_args": args, "algo_args": algo_args, "env_args": env_args}
    output = json.dumps(convert_json(config), indent=4, sort_keys=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as out:
        out.write(output)
