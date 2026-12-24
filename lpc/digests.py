"""Compute digests (short fingerprints) that show if two arrays are equal."""

from __future__ import annotations

import hashlib

import numpy as np


def array_digest(values: np.ndarray) -> str:
    """Return the SHA-256 fingerprint of a float64 array.

    The digest covers the IEEE-754 binary64 values, little-endian, in
    row-major (C) order. It is a bitwise fingerprint without a shape or
    dtype prefix. Thus ``sha256`` of ``ctx.whiten.tobytes()`` on a
    little-endian host gives the same string, and a signed zero or a NaN
    payload changes it. The order is that of the logical array: a copy in
    Fortran order or as ``>f8`` gives the same digest, a transpose does
    not.

    Parameters
    ----------
    values : np.ndarray
        Array of 64-bit floats, in either byte order.

    Returns
    -------
    str
        64 lowercase hexadecimal characters.

    Raises
    ------
    TypeError
        If the dtype is not a 64-bit float. No value is converted silently.
    """
    array = np.asarray(values)
    if array.dtype.kind != "f" or array.dtype.itemsize != 8:
        raise TypeError(
            f"array_digest needs a 64-bit float array, got {array.dtype}"
        )
    return hashlib.sha256(
        np.asarray(array, dtype="<f8").tobytes(order="C")
    ).hexdigest()


def index_digest(values: np.ndarray) -> str:
    """Return the SHA-256 fingerprint of a signed integer array.

    This is the integer form of ``array_digest``. The digest covers the
    integers as little-endian int64, in row-major (C) order, without a
    shape or dtype prefix. It identifies an index array, for example the
    leaf of each (state, draw) pair in a regression tree. A signed integer
    of any width becomes int64 first. This change loses nothing, so the
    same values give the same digest.

    Parameters
    ----------
    values : np.ndarray
        Array of signed integers, in either byte order.

    Returns
    -------
    str
        64 lowercase hexadecimal characters.

    Raises
    ------
    TypeError
        If the dtype is not a signed integer: a float, an unsigned integer
        or a boolean. No value is converted silently.
    """
    array = np.asarray(values)
    if array.dtype.kind != "i":
        raise TypeError(
            f"index_digest needs a signed integer array, got {array.dtype}"
        )
    return hashlib.sha256(
        np.asarray(array, dtype="<i8").tobytes(order="C")
    ).hexdigest()
