import sys
import os
import pytest

# Add the root directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils import format_timestamp

def test_format_timestamp():
    """
    Tests the format_timestamp function from utils.py
    """
    assert format_timestamp(0) == "00:00.000"
    assert format_timestamp(1) == "00:01.000"
    assert format_timestamp(12.345) == "00:12.345"
    assert format_timestamp(3661.1) == "01:01:01.100"
    assert format_timestamp(3600, always_include_hours=True) == "01:00:00.000"
    assert format_timestamp(59, always_include_hours=True) == "00:00:59.000"
    assert format_timestamp(59, always_include_hours=False) == "00:59.000"
    assert format_timestamp(123.456, fractionalSeperator=",") == "02:03,456"
