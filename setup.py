from setuptools import find_packages, setup

setup(
    name="harl",
    version="1.1.0",
    description="CHDP: Cooperative Hybrid Diffusion Policies for Reinforcement Learning in Parameterized Action Space (AAAI 2026)",
    packages=find_packages(),
    license="MIT",
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12.0",
        "numpy<2.0",
        "pyyaml",
        "gym>=0.21,<0.26",
        "cloudpickle",
        "pygame",
    ],
    extras_require={
        "logging": ["tensorboardX", "wandb", "setproctitle"],
    },
)
