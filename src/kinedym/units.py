from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pickle import UnpicklingError
from typing import Any

import pint

_UNSCALED_DIMENSIONLESS = re.compile(r"\b(?:fraction|unitless)\b")


@dataclass(frozen=True, slots=True)
class Unit:
    text: str
    canonical: str
    dimensionality: str

    def to_json(self) -> dict[str, str]:
        return {
            "text": self.text,
            "canonical": self.canonical,
            "dimensionality": self.dimensionality,
        }


class UnitError(ValueError):
    pass


class UnitSystem:
    def __init__(self, *, cache_folder: str | None = None) -> None:
        self._registry: Any = pint.UnitRegistry(
            autoconvert_offset_to_baseunit=True, cache_folder=cache_folder
        )
        self._define_aliases()

    def parse(self, unit_text: str) -> Unit:
        try:
            parsed = self._registry.Unit(self._normalize(unit_text))
        except pint.errors.PintError as error:
            msg = f"invalid unit {unit_text!r}: {error}"
            raise UnitError(msg) from error
        except Exception as error:
            # pint's expression parser can raise plain ValueError,
            # AttributeError, ZeroDivisionError, etc. (not just PintError)
            # for malformed unit text such as "5", "()", or "1/0" -- these
            # must surface as a clean UNIT001 diagnostic, not an unhandled
            # traceback that crashes the whole compile.
            msg = f"invalid unit {unit_text!r}: {error}"
            raise UnitError(msg) from error

        return Unit(
            text=unit_text,
            canonical=f"{parsed:~}" or "unitless",
            dimensionality=str(parsed.dimensionality),
        )

    def compatible(self, left: str | Unit, right: str | Unit) -> bool:
        left_unit = self._as_pint_unit(left)
        right_unit = self._as_pint_unit(right)
        return bool(left_unit.is_compatible_with(right_unit))

    def conversion_factor(self, source: str | Unit, target: str | Unit) -> float:
        source_unit = self._as_pint_unit(source)
        target_unit = self._as_pint_unit(target)
        try:
            return float((1 * source_unit).to(target_unit).magnitude)
        except pint.errors.DimensionalityError as error:
            msg = f"cannot convert from {source!r} to {target!r}"
            raise UnitError(msg) from error

    def conversion_parameters(
        self, source: str | Unit, target: str | Unit
    ) -> tuple[float, float]:
        source_unit = self._as_pint_unit(source)
        target_unit = self._as_pint_unit(target)
        try:
            zero = float(
                self._registry.Quantity(0, source_unit).to(target_unit).magnitude
            )
            one = float(
                self._registry.Quantity(1, source_unit).to(target_unit).magnitude
            )
        except pint.errors.DimensionalityError as error:
            msg = f"cannot convert from {source!r} to {target!r}"
            raise UnitError(msg) from error
        return one - zero, zero

    def difference_unit(self, unit_text: str) -> str:
        """Return the unit of an error difference, including delta temperature."""
        unit = self._as_pint_unit(unit_text)
        try:
            points = [
                self._registry.Quantity(value, unit).to_base_units()
                for value in (0, 1, 2)
            ]
            zero, one, two = (float(point.magnitude) for point in points)
            if not all(
                math.isfinite(value) for value in (zero, one, two)
            ) or not math.isclose(zero / 2 + two / 2, one, rel_tol=1e-12, abs_tol=0.0):
                raise UnitError(
                    "tolerance quantities require affine units, not nonlinear units"
                )
            difference = self._registry.Quantity(1, unit) - self._registry.Quantity(
                0, unit
            )
            return str(difference.units)
        except (pint.errors.PintError, ArithmeticError, ValueError) as error:
            raise UnitError(
                f"invalid tolerance difference unit {unit_text!r}: {error}"
            ) from error

    def difference_conversion_factor(self, source: str, target: str) -> float:
        """Convert error-interval magnitudes without absolute-unit offsets."""
        source_unit = self.difference_unit(source)
        target_unit = self.difference_unit(target)
        factor = self.conversion_factor(source_unit, target_unit)
        if not math.isfinite(factor) or factor <= 0:
            raise UnitError(
                "tolerance unit conversion must have a positive finite scale"
            )
        return factor

    def dimension(self, unit: str | Unit) -> str:
        return str(self._as_pint_unit(unit).dimensionality)

    def multiply(self, left: str | Unit, right: str | Unit) -> Unit:
        pint_unit = self._as_pint_unit(left) * self._as_pint_unit(right)
        left_text = left.text if isinstance(left, Unit) else left
        right_text = right.text if isinstance(right, Unit) else right
        if isinstance(right, Unit) and any(operator in right_text for operator in "*/"):
            right_text = f"({right_text})"
        text = f"{left_text}*{right_text}" if right_text != "1" else left_text
        return Unit(
            text=text,
            canonical=f"{pint_unit:~}" or "unitless",
            dimensionality=str(pint_unit.dimensionality),
        )

    def divide(self, left: str | Unit, right: str | Unit) -> Unit:
        pint_unit = self._as_pint_unit(left) / self._as_pint_unit(right)
        left_text = left.text if isinstance(left, Unit) else left
        right_text = right.text if isinstance(right, Unit) else right
        if isinstance(right, Unit) and any(operator in right_text for operator in "*/"):
            right_text = f"({right_text})"
        text = f"{left_text}/{right_text}" if right_text != "1" else left_text
        return Unit(
            text=text,
            canonical=f"{pint_unit:~}" or "unitless",
            dimensionality=str(pint_unit.dimensionality),
        )

    def power(self, base: str | Unit, exponent: float) -> Unit:
        pint_unit = self._as_pint_unit(base) ** exponent
        base_text = base.text if isinstance(base, Unit) else base
        if exponent == int(exponent) and exponent != 1:
            text = f"({base_text})**{int(exponent)}"
        elif exponent != 1:
            text = f"({base_text})**{exponent}"
        else:
            text = base_text
        return Unit(
            text=text,
            canonical=f"{pint_unit:~}" or "unitless",
            dimensionality=str(pint_unit.dimensionality),
        )

    def _as_pint_unit(self, unit: str | Unit) -> Any:
        # Derived units retain source-style text for diagnostics, but that
        # text can be ambiguous when reparsed (for example, ``a/b*c``).
        # Canonical Pint text is the lossless internal representation.
        text = unit.canonical if isinstance(unit, Unit) else unit
        try:
            return self._registry.Unit(self._normalize(text))
        except Exception as error:
            raise UnitError(f"invalid unit {text!r}: {error}") from error

    def _define_aliases(self) -> None:
        aliases = [
            "hour = 3600 * second = h",
            "count = []",
        ]
        for alias in aliases:
            try:
                self._registry.define(alias)
            except pint.errors.DefinitionSyntaxError:
                continue

    def _normalize(self, unit_text: str) -> str:
        expression = unit_text.strip().replace("^", "**")
        # Pint keeps named dimensionless units in products. Use its identity
        # so unscaled fractions disappear from compound units.
        return _UNSCALED_DIMENSIONLESS.sub("dimensionless", expression)


_default_unit_system: UnitSystem | None = None


def default_unit_system() -> UnitSystem:
    """Return a process-wide shared ``UnitSystem``.

    Building a ``UnitSystem`` constructs a full ``pint.UnitRegistry`` and is
    expensive relative to the unit lookups it services. ``UnitSystem`` holds
    no mutable state after ``__init__``, so a single instance can safely
    stand in for every caller that would otherwise write ``UnitSystem()`` as
    an implicit default -- callers that need an isolated registry can still
    construct their own.
    """
    global _default_unit_system
    if _default_unit_system is None:
        try:
            _default_unit_system = UnitSystem(cache_folder=":auto:")
        except (OSError, EOFError, UnpicklingError):
            # Read-only caches and interrupted writes must not prevent checking.
            _default_unit_system = UnitSystem()
    return _default_unit_system


#: Pint abbreviates litres in lower case; pharmacology writes `L`.
_CONVENTIONAL_SYMBOLS = {"l": "L", "ml": "mL", "ul": "uL", "µl": "µL", "dl": "dL"}


_NAMES_FOR_ONE = frozenset({"", "1", "dimensionless", "unitless", "fraction"})


def display_unit_text(unit: Unit | str) -> str:
    """Compact, conventional text for a unit: `1/h`, `mg/L`, `unitless`."""
    if isinstance(unit, str):
        try:
            canonical = default_unit_system().parse(unit).canonical
        except UnitError:
            return unit
    else:
        canonical = unit.canonical
    words = canonical.replace(" ** ", "^").split(" ")
    # Alternate factor, operator, factor...; drop factors that are only
    # names for 1 (`mg/h/unitless` is `mg/h`).
    factors = [("*", word) for word in words[:1]] + list(
        zip(words[1::2], words[2::2], strict=False)
    )
    kept = [
        (operator, factor)
        for operator, factor in factors
        if factor.split("^")[0] not in _NAMES_FOR_ONE
    ]
    if not kept:
        return "unitless"
    text = ""
    for operator, factor in kept:
        symbol, power, exponent = factor.partition("^")
        text += operator + _CONVENTIONAL_SYMBOLS.get(symbol, symbol) + power + exponent
    return text[1:] if text.startswith("*") else f"1{text}"
