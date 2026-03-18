"""
data_loader.py
--------------
Handles ingestion and validation of the assumptions CSV file.
Converts raw CSV key-value pairs into a typed ModelParameters instance.
"""

import os
import logging
from typing import Optional

import pandas as pd

from src.config import ModelParameters, PARAMETER_BOUNDS

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when a loaded parameter fails validation checks."""


class DataLoader:
    """
    Loads financial model assumptions from a CSV file.

    The CSV must have at minimum two columns:
        - ``parameter``: name of the assumption (str)
        - ``value``:     numeric value of the assumption (float or int)

    Optional columns (``unit``, ``description``) are logged but not used
    in computation.

    Parameters
    ----------
    filepath : str
        Path to the assumptions CSV file.

    Examples
    --------
    >>> loader = DataLoader("data/assumptions.csv")
    >>> params = loader.load()
    >>> print(params.wacc)
    0.1
    """

    REQUIRED_COLUMNS = {"parameter", "value"}

    def __init__(self, filepath: str) -> None:
        self.filepath = filepath
        self._raw: Optional[pd.DataFrame] = None
        self._params: Optional[ModelParameters] = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load(self) -> ModelParameters:
        """
        Read, validate and parse the CSV into a ModelParameters instance.

        Returns
        -------
        ModelParameters
            Fully populated parameter object.

        Raises
        ------
        FileNotFoundError
            If the CSV file does not exist at the given path.
        DataValidationError
            If required columns are missing or parameter values are
            outside acceptable bounds.
        """
        self._read_csv()
        self._validate_columns()
        raw_dict = self._to_dict()
        self._validate_bounds(raw_dict)
        self._params = self._build_model_params(raw_dict)
        logger.info("Successfully loaded %d parameters from '%s'",
                    len(raw_dict), self.filepath)
        return self._params

    @property
    def raw_dataframe(self) -> Optional[pd.DataFrame]:
        """Return the raw DataFrame (available after :meth:`load` is called)."""
        return self._raw

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_csv(self) -> None:
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Assumptions file not found: '{self.filepath}'. "
                "Please ensure the path is correct."
            )
        self._raw = pd.read_csv(self.filepath)
        logger.debug("Read CSV with shape %s", self._raw.shape)

    def _validate_columns(self) -> None:
        missing = self.REQUIRED_COLUMNS - set(self._raw.columns.str.lower())
        if missing:
            raise DataValidationError(
                f"CSV is missing required column(s): {missing}. "
                f"Found columns: {list(self._raw.columns)}"
            )
        # Normalise column names
        self._raw.columns = self._raw.columns.str.lower().str.strip()

    def _to_dict(self) -> dict:
        """Convert parameter/value rows into a Python dictionary."""
        result = {}
        for _, row in self._raw.iterrows():
            key = str(row["parameter"]).strip()
            val = row["value"]
            try:
                # Try int first (e.g., project_life = 10)
                if float(val) == int(float(val)):
                    result[key] = int(float(val))
                else:
                    result[key] = float(val)
            except (ValueError, TypeError):
                # Keep as string if not numeric
                result[key] = val
        return result

    def _validate_bounds(self, params: dict) -> None:
        """Check all parameters against defined bounds in config."""
        warnings = []
        for param, (lo, hi) in PARAMETER_BOUNDS.items():
            if param in params:
                val = params[param]
                if not (lo <= val <= hi):
                    warnings.append(
                        f"  '{param}' = {val} is outside expected range [{lo}, {hi}]"
                    )
        if warnings:
            msg = "Parameter validation warnings:\n" + "\n".join(warnings)
            logger.warning(msg)
            # Raise only for clearly unreasonable values (outside 10× bounds)
            critical = []
            for param, (lo, hi) in PARAMETER_BOUNDS.items():
                if param in params:
                    val = params[param]
                    span = hi - lo
                    if val < lo - 10 * span or val > hi + 10 * span:
                        critical.append(f"'{param}' = {val}")
            if critical:
                raise DataValidationError(
                    "Critical parameter(s) are extreme outliers: " +
                    ", ".join(critical)
                )

    @staticmethod
    def _build_model_params(raw: dict) -> ModelParameters:
        """
        Populate ModelParameters from raw dict, applying defaults for
        any keys not present in the CSV.
        """
        defaults = ModelParameters()
        field_names = {f.name for f in defaults.__dataclass_fields__.values()}  # type: ignore[attr-defined]

        kwargs = {}
        for name in field_names:
            if name in raw:
                kwargs[name] = raw[name]
            # else: use dataclass default

        return ModelParameters(**kwargs)
