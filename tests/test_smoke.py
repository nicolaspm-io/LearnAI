"""Smoke tests verifying package structure and reproducibility defaults."""

from learnai import __version__
from learnai.config import RANDOM_SEED, ExperimentConfig


def test_version_and_seed() -> None:
    assert __version__ == "0.1.0"
    assert RANDOM_SEED == 439
    cfg = ExperimentConfig()
    assert cfg.seed == 439
    assert 0.0 < cfg.ppr_alpha < 1.0
    assert cfg.max_api_budget_gbp <= 10.0
