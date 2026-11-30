"""Require exact episode grids; seed presence alone is insufficient."""
from itertools import product
from collections.abc import Mapping, Sequence
import pandas as pd


def assert_episode_grid(frame: pd.DataFrame, dimensions: Mapping[str, Sequence]) -> None:
    keys = list(dimensions)
    missing_columns = set(keys) - set(frame.columns)
    if missing_columns:
        raise ValueError(f'missing grid columns: {sorted(missing_columns)}')
    if frame[keys].isna().any().any():
        raise ValueError('null episode keys')
    if frame.duplicated(keys).any():
        raise ValueError('duplicate episode keys')
    expected = set(product(*(list(dimensions[k]) for k in keys)))
    observed = set(frame[keys].itertuples(index=False, name=None))
    missing, extra = expected-observed, observed-expected
    if missing or extra:
        raise ValueError(f'incomplete episode grid: missing={len(missing)}, extra={len(extra)}; '
                         f'missing examples={list(missing)[:3]}, extra examples={list(extra)[:3]}')
