"""AlphaFactorRegistry: Extensible Interface for Formulaic Alpha (AlphaGen).

Allows automatically discovered alpha factors to be plugged into the feature pipeline
without modifying the underlying data unification or modeling architecture.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional
import pandas as pd

logger = logging.getLogger("fusion.alpha_registry")


class AlphaFactorRegistry:
    """Registry for formulaic alpha factors (e.g. from AlphaGen genetic programming)."""

    _factors: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {}

    @classmethod
    def register(cls, name: str, func: Optional[Callable[[pd.DataFrame], pd.Series]] = None):
        """Register a new formulaic alpha factor computation function.
        Supports both direct call `register('name', fn)` and decorator `@register('name')`.
        """
        def decorator(f: Callable[[pd.DataFrame], pd.Series]):
            if name in cls._factors:
                logger.warning("Overwriting existing alpha factor: %s", name)
            cls._factors[name] = f
            logger.info("Registered alpha factor: %s", name)
            return f

        if func is None:
            return decorator
        return decorator(func)

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a factor from the registry."""
        if name in cls._factors:
            del cls._factors[name]

    @classmethod
    def list_factors(cls) -> List[str]:
        """Return list of all registered alpha factor names."""
        return list(cls._factors.keys())

    @classmethod
    def compute_all(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all registered alpha factors and return as a new DataFrame."""
        if not cls._factors:
            return pd.DataFrame(index=df.index)

        out = pd.DataFrame(index=df.index)
        for name, func in cls._factors.items():
            try:
                out[name] = func(df)
            except Exception as e:
                logger.error("Failed to compute alpha factor %s: %s", name, e)
                out[name] = 0.0
        return out
