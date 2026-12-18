"""Critic registry."""

from harl.algorithms.critics.twin_continuous_q_critic import TwinContinuousQCritic

CRITIC_REGISTRY = {

    "CHDP": TwinContinuousQCritic,
}
