"""Core SWITCH module with utility functions."""


def toggle(value: bool) -> bool:
    """Toggle a boolean value."""
    return not value


def switch_case(value: str, cases: dict, default=None):
    """Switch-case implementation for Python.

    Args:
        value: The value to match against cases
        cases: Dictionary mapping case values to results
        default: Default value if no match found

    Returns:
        The matched result or default value
    """
    return cases.get(value, default)


def swap(a, b):
    """Swap two values and return them as a tuple."""
    return b, a


def switch_values(lst: list, idx1: int, idx2: int) -> list:
    """Switch values at two indices in a list.

    Args:
        lst: The input list
        idx1: First index
        idx2: Second index

    Returns:
        New list with values at idx1 and idx2 swapped

    Raises:
        IndexError: If either index is out of bounds
    """
    if idx1 < 0 or idx1 >= len(lst) or idx2 < 0 or idx2 >= len(lst):
        raise IndexError("Index out of bounds")

    result = lst.copy()
    result[idx1], result[idx2] = result[idx2], result[idx1]
    return result
