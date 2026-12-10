"""Test helpers: skip / need / raises (pytest only)."""
from __future__ import annotations

import importlib

import pytest


def skip(reason: str):
    pytest.skip(reason)


def need(module: str):
    try:
        return importlib.import_module(module)
    except ImportError:
        skip(f"{module} is not installed")


def raises(exc, fn, *args, **kw):
    """Assert that fn(*args, **kw) raises `exc`; return the exception."""
    try:
        fn(*args, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")
