from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, override

import numpy as np
from numpy.polynomial import polynomial as poly
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .joint_mapping_cfg import JointMappingCfg, LookupTableJointMappingCfg, PolynomialJointMappingCfg


class JointMapping(ABC):
    """Converts a joint-space command to a directly actuated joint command."""

    @abstractmethod
    def __init__(self, cfg: JointMappingCfg) -> None:
        """Initialize the mapping from its configuration."""
        cfg.validate()
        self.cfg = cfg

    @property
    def actuator_joint(self) -> str:
        return self.cfg.actuator_joint

    @abstractmethod
    def position(self, target: float) -> float:
        """Convert a position target for the commanded joint to the actuator target."""

    @abstractmethod
    def velocity(self, current_position: float, target: float) -> float:
        """Convert a velocity target using the commanded joint's current position.

        Args:
            current_position: Current position of the commanded joint.
            target: Velocity target for the commanded joint.

        Returns:
            Velocity target for the actuator joint.
        """


class PolynomialJointMapping(JointMapping):
    """Maps joint position and velocity targets through a polynomial."""

    cfg: PolynomialJointMappingCfg

    def __init__(self, cfg: PolynomialJointMappingCfg) -> None:
        super().__init__(cfg)
        self._position = poly.Polynomial(cfg.coefficients)
        self._derivative = self._position.deriv()

    @override
    def position(self, target: float) -> float:
        return float(self._position(target))

    @override
    def velocity(self, current_position: float, target: float) -> float:
        return float(self._derivative(current_position) * target)


class LookupTableJointMapping(JointMapping):
    """Maps joint commands through tabulated positions and derivatives."""

    cfg: LookupTableJointMappingCfg

    def __init__(self, cfg: LookupTableJointMappingCfg) -> None:
        super().__init__(cfg)
        self.column_names = (self.cfg.input_column, self.cfg.output_column, self.cfg.derivative_column)

        header, rows = _read_csv(self.cfg.csv_path)
        self._validate_file_structure(header, rows)

        input_positions, output_positions, derivatives = self._parse_relevant_columns(header, rows)
        self._validate_input_order(input_positions)

        self._input_positions = input_positions
        self._output_positions = output_positions
        self._derivatives = derivatives

    @override
    def position(self, target: float) -> float:
        return self.cfg.output_scale * self._interpolate(target, self._output_positions) + self.cfg.output_offset

    @override
    def velocity(self, current_position: float, target: float) -> float:
        return self.cfg.output_scale * self._interpolate(current_position, self._derivatives) * target

    def _interpolate(self, position: float, values: NDArray[np.float64]) -> float:
        lower, upper = self._input_positions.item(0), self._input_positions.item(-1)
        if position < lower or position > upper:
            if self.cfg.out_of_range == "error":
                raise ValueError(f"Position {position} is outside [{lower}, {upper}]")
            else:
                position = np.clip(position, lower, upper)
        return np.interp(position, self._input_positions, values)

    def _validate_file_structure(self, header: list[str], rows: list[list[str]]) -> None:
        """Require unambiguous selected headers and at least two complete rows."""
        for column in self.column_names:
            if header.count(column) != 1:
                raise ValueError(
                    f"Invalid CSV file {self.cfg.csv_path}: header must contain column {column!r} exactly once"
                )
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Invalid CSV file {self.cfg.csv_path}: each row must have an equal number of columns")
        if len(rows) < 2:
            raise ValueError(f"Invalid CSV file {self.cfg.csv_path}: interpolation requires at least two data rows")

    def _parse_relevant_columns(
        self, header: list[str], rows: list[list[str]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return input, output, and derivative columns in that order."""
        column_indices = [header.index(column) for column in self.column_names]
        raw = np.asarray(rows, dtype=str)[:, column_indices]
        try:
            parsed = raw.astype(float)
        except ValueError as exc:
            raise ValueError(
                f"Invalid CSV file {self.cfg.csv_path}: columns {self.column_names} must only contain numbers"
            ) from exc
        if not np.all(np.isfinite(parsed)):
            raise ValueError(
                f"Invalid CSV file {self.cfg.csv_path}: columns {self.column_names} must only contain finite numbers"
            )
        return parsed[:, 0], parsed[:, 1], parsed[:, 2]

    def _validate_input_order(self, input_positions: NDArray[np.float64]) -> None:
        """Reject duplicate or descending input positions."""
        if np.any(input_positions[1:] <= input_positions[:-1]):
            raise ValueError(f"Invalid CSV file {self.cfg.csv_path}: input positions must be strictly increasing.")


class AnalyticalJointMapping(JointMapping):
    """Placeholder for mappings defined by analytical expressions."""


def _read_csv(filepath: Path) -> tuple[list[str], list[list[str]]]:
    """Read the CSV file and return the raw header and rows.

    This function assumes the file has a header.
    """
    with filepath.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file, strict=True)
        try:
            header = next(reader, [])
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError(f"Could not read CSV file {filepath}") from exc
    return header, rows
