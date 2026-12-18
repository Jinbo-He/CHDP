"""Runner registry."""
from harl.runners.off_policy_ha_runner import CHDPRunner

RUNNER_REGISTRY = {
    "CHDP": CHDPRunner,
}

__all__ = ["CHDPRunner", "RUNNER_REGISTRY"]
