"""Comprehensive tests for the switch module."""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from switch import toggle, switch_case, swap, switch_values


class TestToggle:
    """Comprehensive tests for the toggle function."""

    def test_toggle_true_returns_false(self):
        """Test that toggling True returns False."""
        assert toggle(True) is False

    def test_toggle_false_returns_true(self):
        """Test that toggling False returns True."""
        assert toggle(False) is True

    def test_toggle_twice_returns_original(self):
        """Test that double toggle returns original value."""
        original = True
        assert toggle(toggle(original)) is original
        original = False
        assert toggle(toggle(original)) is original

    def test_toggle_multiple_times(self):
        """Test toggle behavior over multiple iterations."""
        value = True
        for i in range(10):
            value = toggle(value)
            expected = (i % 2 == 0)  # True after odd toggles, False after even
            assert value is not expected

    def test_toggle_preserves_boolean_type(self):
        """Test that toggle always returns a boolean type."""
        result_from_true = toggle(True)
        result_from_false = toggle(False)
        assert isinstance(result_from_true, bool)
        assert isinstance(result_from_false, bool)

    def test_toggle_with_truthy_value(self):
        """Test toggle with truthy non-boolean value."""
        # Python's not operator converts truthy values
        assert toggle(1) is False
        assert toggle("string") is False
        assert toggle([1, 2, 3]) is False

    def test_toggle_with_falsy_value(self):
        """Test toggle with falsy non-boolean value."""
        assert toggle(0) is True
        assert toggle("") is True
        assert toggle([]) is True
        assert toggle(None) is True


class TestSwitchCase:
    """Comprehensive tests for the switch_case function."""

    def test_switch_case_match(self):
        """Test basic case matching."""
        cases = {'a': 1, 'b': 2, 'c': 3}
        assert switch_case('b', cases) == 2

    def test_switch_case_first_key(self):
        """Test matching first key in cases."""
        cases = {'first': 'value1', 'second': 'value2'}
        assert switch_case('first', cases) == 'value1'

    def test_switch_case_last_key(self):
        """Test matching last key in cases."""
        cases = {'first': 'value1', 'second': 'value2', 'third': 'value3'}
        assert switch_case('third', cases) == 'value3'

    def test_switch_case_no_match_returns_none(self):
        """Test that no match returns None by default."""
        cases = {'a': 1, 'b': 2}
        assert switch_case('z', cases) is None

    def test_switch_case_no_match_returns_default(self):
        """Test that no match returns specified default."""
        cases = {'a': 1, 'b': 2}
        assert switch_case('z', cases, default='not found') == 'not found'

    def test_switch_case_default_none_explicit(self):
        """Test explicit None default."""
        cases = {'a': 1}
        assert switch_case('missing', cases, default=None) is None

    def test_switch_case_default_zero(self):
        """Test that default=0 works correctly."""
        cases = {'a': 1}
        assert switch_case('missing', cases, default=0) == 0

    def test_switch_case_default_false(self):
        """Test that default=False works correctly."""
        cases = {'a': True}
        assert switch_case('missing', cases, default=False) is False

    def test_switch_case_default_empty_string(self):
        """Test that default='' works correctly."""
        cases = {'a': 'value'}
        assert switch_case('missing', cases, default='') == ''

    def test_switch_case_empty_cases(self):
        """Test with empty cases dictionary."""
        assert switch_case('a', {}, default=0) == 0
        assert switch_case('a', {}) is None

    def test_switch_case_with_callable_values(self):
        """Test switch_case with lambda functions as values."""
        cases = {
            'add': lambda x, y: x + y,
            'sub': lambda x, y: x - y,
            'mul': lambda x, y: x * y,
        }
        result = switch_case('add', cases)
        assert result(2, 3) == 5
        result = switch_case('mul', cases)
        assert result(4, 5) == 20

    def test_switch_case_with_integer_keys(self):
        """Test switch_case with integer keys."""
        cases = {1: 'one', 2: 'two', 3: 'three'}
        assert switch_case(2, cases) == 'two'

    def test_switch_case_with_tuple_keys(self):
        """Test switch_case with tuple keys."""
        cases = {(1, 2): 'pair1', (3, 4): 'pair2'}
        assert switch_case((1, 2), cases) == 'pair1'

    def test_switch_case_with_mixed_type_values(self):
        """Test switch_case with different value types."""
        cases = {
            'int': 42,
            'str': 'hello',
            'list': [1, 2, 3],
            'dict': {'nested': 'value'},
            'none': None,
        }
        assert switch_case('int', cases) == 42
        assert switch_case('str', cases) == 'hello'
        assert switch_case('list', cases) == [1, 2, 3]
        assert switch_case('dict', cases) == {'nested': 'value'}
        assert switch_case('none', cases) is None

    def test_switch_case_none_as_key(self):
        """Test switch_case with None as a key."""
        cases = {None: 'null_value', 'other': 'other_value'}
        assert switch_case(None, cases) == 'null_value'

    def test_switch_case_boolean_keys(self):
        """Test switch_case with boolean keys."""
        cases = {True: 'yes', False: 'no'}
        assert switch_case(True, cases) == 'yes'
        assert switch_case(False, cases) == 'no'

    def test_switch_case_large_dictionary(self):
        """Test switch_case with a large number of cases."""
        cases = {f'key_{i}': i for i in range(1000)}
        assert switch_case('key_500', cases) == 500
        assert switch_case('key_999', cases) == 999
        assert switch_case('key_1000', cases) is None


class TestSwap:
    """Comprehensive tests for the swap function."""

    def test_swap_integers(self):
        """Test swapping two integers."""
        a, b = swap(1, 2)
        assert a == 2 and b == 1

    def test_swap_negative_integers(self):
        """Test swapping negative integers."""
        a, b = swap(-5, -10)
        assert a == -10 and b == -5

    def test_swap_floats(self):
        """Test swapping float values."""
        a, b = swap(1.5, 2.5)
        assert a == 2.5 and b == 1.5

    def test_swap_strings(self):
        """Test swapping two strings."""
        a, b = swap('hello', 'world')
        assert a == 'world' and b == 'hello'

    def test_swap_empty_strings(self):
        """Test swapping empty strings."""
        a, b = swap('', 'hello')
        assert a == 'hello' and b == ''

    def test_swap_mixed_types(self):
        """Test swapping different types."""
        a, b = swap(42, 'answer')
        assert a == 'answer' and b == 42

    def test_swap_none_values(self):
        """Test swapping with None."""
        a, b = swap(None, 'value')
        assert a == 'value' and b is None

    def test_swap_both_none(self):
        """Test swapping two None values."""
        a, b = swap(None, None)
        assert a is None and b is None

    def test_swap_lists(self):
        """Test swapping list objects."""
        list1 = [1, 2, 3]
        list2 = [4, 5, 6]
        a, b = swap(list1, list2)
        assert a == [4, 5, 6] and b == [1, 2, 3]

    def test_swap_dictionaries(self):
        """Test swapping dictionary objects."""
        dict1 = {'a': 1}
        dict2 = {'b': 2}
        a, b = swap(dict1, dict2)
        assert a == {'b': 2} and b == {'a': 1}

    def test_swap_identical_values(self):
        """Test swapping identical values."""
        a, b = swap(5, 5)
        assert a == 5 and b == 5

    def test_swap_boolean_values(self):
        """Test swapping boolean values."""
        a, b = swap(True, False)
        assert a is False and b is True

    def test_swap_tuples(self):
        """Test swapping tuple objects."""
        t1 = (1, 2)
        t2 = (3, 4)
        a, b = swap(t1, t2)
        assert a == (3, 4) and b == (1, 2)

    def test_swap_preserves_references(self):
        """Test that swap preserves object references."""
        obj1 = {'key': 'value1'}
        obj2 = {'key': 'value2'}
        a, b = swap(obj1, obj2)
        assert a is obj2
        assert b is obj1


class TestSwitchValues:
    """Comprehensive tests for the switch_values function."""

    def test_switch_values_basic(self):
        """Test basic value switching."""
        lst = [1, 2, 3, 4, 5]
        result = switch_values(lst, 0, 4)
        assert result == [5, 2, 3, 4, 1]

    def test_switch_values_does_not_modify_original(self):
        """Test that original list is not modified."""
        lst = [1, 2, 3]
        original = lst.copy()
        switch_values(lst, 0, 2)
        assert lst == original

    def test_switch_values_same_index(self):
        """Test switching same index with itself."""
        lst = [1, 2, 3]
        result = switch_values(lst, 1, 1)
        assert result == [1, 2, 3]

    def test_switch_values_adjacent(self):
        """Test switching adjacent elements."""
        lst = ['a', 'b', 'c']
        result = switch_values(lst, 0, 1)
        assert result == ['b', 'a', 'c']

    def test_switch_values_first_and_last(self):
        """Test switching first and last elements."""
        lst = [1, 2, 3, 4, 5]
        result = switch_values(lst, 0, 4)
        assert result == [5, 2, 3, 4, 1]

    def test_switch_values_middle_elements(self):
        """Test switching middle elements."""
        lst = [1, 2, 3, 4, 5]
        result = switch_values(lst, 1, 3)
        assert result == [1, 4, 3, 2, 5]

    def test_switch_values_reversed_indices(self):
        """Test that order of indices doesn't matter."""
        lst = [1, 2, 3, 4, 5]
        result1 = switch_values(lst, 1, 3)
        result2 = switch_values(lst, 3, 1)
        assert result1 == result2

    def test_switch_values_with_strings(self):
        """Test switching string values."""
        lst = ['apple', 'banana', 'cherry']
        result = switch_values(lst, 0, 2)
        assert result == ['cherry', 'banana', 'apple']

    def test_switch_values_with_mixed_types(self):
        """Test switching mixed type values."""
        lst = [1, 'two', 3.0, None, [5]]
        result = switch_values(lst, 1, 3)
        assert result == [1, None, 3.0, 'two', [5]]

    def test_switch_values_with_none(self):
        """Test switching None values."""
        lst = [None, 1, 2]
        result = switch_values(lst, 0, 2)
        assert result == [2, 1, None]

    def test_switch_values_two_element_list(self):
        """Test switching in a two-element list."""
        lst = ['a', 'b']
        result = switch_values(lst, 0, 1)
        assert result == ['b', 'a']

    def test_switch_values_single_element_same_index(self):
        """Test single element list with same index."""
        lst = ['only']
        result = switch_values(lst, 0, 0)
        assert result == ['only']

    def test_switch_values_index_out_of_bounds_high(self):
        """Test with index exceeding list length."""
        lst = [1, 2, 3]
        with pytest.raises(IndexError) as excinfo:
            switch_values(lst, 0, 5)
        assert "Index out of bounds" in str(excinfo.value)

    def test_switch_values_index_out_of_bounds_both(self):
        """Test with both indices out of bounds."""
        lst = [1, 2, 3]
        with pytest.raises(IndexError):
            switch_values(lst, 10, 20)

    def test_switch_values_negative_index_raises(self):
        """Test that negative indices raise IndexError."""
        lst = [1, 2, 3]
        with pytest.raises(IndexError):
            switch_values(lst, -1, 0)

    def test_switch_values_negative_second_index_raises(self):
        """Test that negative second index raises IndexError."""
        lst = [1, 2, 3]
        with pytest.raises(IndexError):
            switch_values(lst, 0, -1)

    def test_switch_values_both_negative_indices(self):
        """Test that both negative indices raise IndexError."""
        lst = [1, 2, 3]
        with pytest.raises(IndexError):
            switch_values(lst, -1, -2)

    def test_switch_values_empty_list(self):
        """Test with empty list raises IndexError."""
        with pytest.raises(IndexError):
            switch_values([], 0, 0)

    def test_switch_values_large_list(self):
        """Test switching in a large list."""
        lst = list(range(1000))
        result = switch_values(lst, 0, 999)
        assert result[0] == 999
        assert result[999] == 0
        assert result[500] == 500

    def test_switch_values_nested_lists(self):
        """Test switching nested list values."""
        lst = [[1, 2], [3, 4], [5, 6]]
        result = switch_values(lst, 0, 2)
        assert result == [[5, 6], [3, 4], [1, 2]]

    def test_switch_values_preserves_references(self):
        """Test that switched objects maintain references."""
        inner1 = [1, 2]
        inner2 = [3, 4]
        lst = [inner1, 'middle', inner2]
        result = switch_values(lst, 0, 2)
        assert result[0] is inner2
        assert result[2] is inner1


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_toggle_with_switch_case(self):
        """Test using toggle result with switch_case."""
        value = True
        toggled = toggle(value)
        cases = {True: 'on', False: 'off'}
        assert switch_case(toggled, cases) == 'off'

    def test_swap_with_switch_values(self):
        """Test swap and switch_values together."""
        lst = [1, 2, 3]
        idx1, idx2 = swap(2, 0)  # Returns (0, 2)
        result = switch_values(lst, idx1, idx2)
        assert result == [3, 2, 1]

    def test_chained_operations(self):
        """Test chaining multiple operations."""
        lst = ['a', 'b', 'c', 'd']
        # First switch
        result = switch_values(lst, 0, 3)
        assert result == ['d', 'b', 'c', 'a']
        # Second switch
        result = switch_values(result, 1, 2)
        assert result == ['d', 'c', 'b', 'a']
