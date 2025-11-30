"""Tests for the switch module."""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from switch import toggle, switch_case, swap, switch_values


class TestToggle:
    """Tests for the toggle function."""

    def test_toggle_true_returns_false(self):
        assert toggle(True) is False

    def test_toggle_false_returns_true(self):
        assert toggle(False) is True

    def test_toggle_twice_returns_original(self):
        original = True
        assert toggle(toggle(original)) is original


class TestSwitchCase:
    """Tests for the switch_case function."""

    def test_switch_case_match(self):
        cases = {'a': 1, 'b': 2, 'c': 3}
        assert switch_case('b', cases) == 2

    def test_switch_case_no_match_returns_none(self):
        cases = {'a': 1, 'b': 2}
        assert switch_case('z', cases) is None

    def test_switch_case_no_match_returns_default(self):
        cases = {'a': 1, 'b': 2}
        assert switch_case('z', cases, default='not found') == 'not found'

    def test_switch_case_empty_cases(self):
        assert switch_case('a', {}, default=0) == 0

    def test_switch_case_with_callable_values(self):
        cases = {
            'add': lambda x, y: x + y,
            'sub': lambda x, y: x - y,
        }
        result = switch_case('add', cases)
        assert result(2, 3) == 5


class TestSwap:
    """Tests for the swap function."""

    def test_swap_integers(self):
        a, b = swap(1, 2)
        assert a == 2 and b == 1

    def test_swap_strings(self):
        a, b = swap('hello', 'world')
        assert a == 'world' and b == 'hello'

    def test_swap_mixed_types(self):
        a, b = swap(42, 'answer')
        assert a == 'answer' and b == 42


class TestSwitchValues:
    """Tests for the switch_values function."""

    def test_switch_values_basic(self):
        lst = [1, 2, 3, 4, 5]
        result = switch_values(lst, 0, 4)
        assert result == [5, 2, 3, 4, 1]

    def test_switch_values_does_not_modify_original(self):
        lst = [1, 2, 3]
        switch_values(lst, 0, 2)
        assert lst == [1, 2, 3]

    def test_switch_values_same_index(self):
        lst = [1, 2, 3]
        result = switch_values(lst, 1, 1)
        assert result == [1, 2, 3]

    def test_switch_values_adjacent(self):
        lst = ['a', 'b', 'c']
        result = switch_values(lst, 0, 1)
        assert result == ['b', 'a', 'c']

    def test_switch_values_index_out_of_bounds(self):
        lst = [1, 2, 3]
        with pytest.raises(IndexError):
            switch_values(lst, 0, 5)

    def test_switch_values_negative_index_raises(self):
        lst = [1, 2, 3]
        with pytest.raises(IndexError):
            switch_values(lst, -1, 0)

    def test_switch_values_empty_list(self):
        with pytest.raises(IndexError):
            switch_values([], 0, 0)
