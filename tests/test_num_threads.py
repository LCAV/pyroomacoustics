import os

import pytest

from pyroomacoustics.parameters import get_num_threads

ENV_VARS = ["PRA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]


@pytest.fixture
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    return monkeypatch


def test_num_threads_default(clean_env):
    assert get_num_threads() == 8


@pytest.mark.parametrize("var", ENV_VARS)
def test_num_threads_from_env(clean_env, var):
    clean_env.setenv(var, "2")
    assert get_num_threads() == 2


def test_num_threads_omp_and_mkl_smallest(clean_env):
    clean_env.setenv("OMP_NUM_THREADS", "3")
    clean_env.setenv("MKL_NUM_THREADS", "5")
    assert get_num_threads() == 3


def test_num_threads_ignores_non_integer_omp(clean_env):
    # OpenMP accepts a nested list such as "4,2"; it should not break import
    clean_env.setenv("OMP_NUM_THREADS", "4,2")
    assert get_num_threads() == 8
