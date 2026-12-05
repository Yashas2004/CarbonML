"""CarbonML: energy-aware ML training under a fixed energy budget."""

from .energy import EnergyMeter, EnergyReport
from .strategies import REGISTRY as STRATEGIES
from .strategies import make_strategy
from .trainer import BudgetSession, TrainConfig

__all__ = ["STRATEGIES", "BudgetSession", "EnergyMeter", "EnergyReport", "TrainConfig", "make_strategy"]
__version__ = "0.1.0"
