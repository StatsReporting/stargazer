"""Results supplied directly for one regression column."""

from collections.abc import Mapping, Set
from copy import deepcopy
from functools import partial
from math import isfinite, isnan
from numbers import Real

from .starlib import _find_duplicates


class ManualResults:
    """Enter coefficients and optional statistics for one Stargazer column.

    Per-term values can be mappings, pandas Series, or positional vectors.
    Supply `terms` to name positional values. Confidence intervals use
    (lower, upper) pairs. Optional statistics can be omitted.
    """

    def __init__(
        self, coefficients, *, terms=None, std_errors=None, p_values=None,
        confidence_intervals=None, nobs=None, r2=None, r2_adj=None,
        dependent_variable=None,
    ):
        if terms is not None:
            terms = _vector(terms, "terms")
            _validate_names(terms, "terms")
        estimates = _by_term(coefficients, terms, "coefficients")
        if not estimates:
            raise ValueError("coefficients must contain at least one term")
        if terms is not None and estimates.keys() != set(terms):
            raise ValueError("terms must match the coefficient names")

        estimates = {
            name: _number(value, f"coefficients[{name!r}]")
            for name, value in estimates.items()
        }
        errors = _optional_by_term(
            std_errors, terms, estimates, "std_errors",
            partial(_optional_number, minimum=0),
        )
        probabilities = _optional_by_term(
            p_values, terms, estimates, "p_values",
            partial(_optional_number, minimum=0, maximum=1),
        )
        intervals = _optional_by_term(
            confidence_intervals, terms, estimates, "confidence_intervals", _interval,
        )
        nobs = _optional_number(nobs, "nobs", minimum=0)
        if nobs is not None and not nobs.is_integer():
            raise ValueError("nobs must be a whole number")
        if dependent_variable is not None and not isinstance(dependent_variable, str):
            raise ValueError("dependent_variable must be a string")

        self._data = {
            "cov_names": tuple(estimates),
            "cov_values": estimates,
            "cov_std_err": errors,
            "p_values": probabilities,
            "conf_int_low_values": {name: pair[0] for name, pair in intervals.items()},
            "conf_int_high_values": {name: pair[1] for name, pair in intervals.items()},
            "nobs": int(nobs) if nobs is not None else None,
            "r2": _optional_number(r2, "r2"),
            "r2_adj": _optional_number(r2_adj, "r2_adj"),
            "dependent_variable": dependent_variable,
        }

    def _extract_data(self):
        return deepcopy(self._data)


def _vector(values, field):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError(f"{field} must be an ordered vector")
    try:
        return tuple(values)
    except TypeError as error:
        raise ValueError(f"{field} must be an ordered vector") from error


def _validate_names(names, field):
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{field} must use nonempty string names")
    duplicates = _find_duplicates(names)
    if duplicates:
        raise ValueError(f"{field} contains duplicate terms: {sorted(duplicates)!r}")


def _by_term(values, terms, field):
    items = getattr(values, "items", None)
    if callable(items):
        entries = list(items())
        _validate_names([name for name, _ in entries], field)
        return dict(entries)
    if terms is None:
        raise ValueError(f"{field} requires terms when supplied as a positional vector")
    vector = _vector(values, field)
    if len(vector) != len(terms):
        raise ValueError(f"{field} must have the same length as terms")
    return dict(zip(terms, vector))


def _optional_by_term(values, terms, estimates, field, parse):
    named = {} if values is None else _by_term(values, terms, field)
    unknown = named.keys() - estimates.keys()
    if unknown:
        raise ValueError(f"{field} contains unknown terms: {sorted(unknown)!r}")
    return {name: parse(named.get(name), f"{field}[{name!r}]") for name in estimates}


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _is_missing(value):
    return value is None or (isinstance(value, Real) and isnan(value))


def _optional_number(value, field, *, minimum=None, maximum=None):
    if _is_missing(value):
        return None
    value = _number(value, field)
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field} must be at most {maximum}")
    return value


def _interval(value, field):
    if _is_missing(value):
        return None, None
    bounds = _vector(value, field)
    if len(bounds) == 2:
        lower, upper = (_optional_number(bound, field) for bound in bounds)
        if lower is None and upper is None:
            return None, None
        if lower is not None and upper is not None and lower <= upper:
            return lower, upper
    raise ValueError(f"{field} must be a (lower, upper) pair with lower <= upper")
