"""Text formatting for human-facing numerical views."""

from kinedym.units import display_unit_text


def format_number(value: float) -> str:
    """Render a float with the shortest round-trip significant digits."""
    return repr(float(value)).removesuffix(".0")


def quantity_label(name: str, unit: str | None) -> str:
    """Label a quantity with its conventional unit when one is known."""
    return name if unit is None else f"{name} [{display_unit_text(unit)}]"
