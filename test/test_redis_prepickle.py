import pickle
import warnings
from unittest.mock import patch

import pytest

from datasketch import MinHashLSH, MinHashLSHEnsemble
from datasketch.aio import AsyncMinHashLSH
from test.test_lsh import fake_redis


@pytest.mark.parametrize("cls", [MinHashLSH, AsyncMinHashLSH, MinHashLSHEnsemble])
@pytest.mark.parametrize("options", [{}, {"prepickle": None}, {"prepickle": True}, {"prepickle": False}])
def test_redis_prepickle_default_and_restore(cls, options):
    backend = "aioredis" if cls is AsyncMinHashLSH else "redis"
    config = {"type": backend, "redis": {}}
    params = {"num_part": 3, "m": 2} if cls is MinHashLSHEnsemble else {"params": (2, 8)}
    expected = options.get("prepickle") is True

    def check_setting(index):
        if cls is MinHashLSHEnsemble:
            assert all(i.prepickle is expected for part in index.indexes for i in part.values())
        else:
            assert index.prepickle is expected

    with patch("redis.Redis", fake_redis), warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        index = cls(num_perm=16, storage_config=config, **params, **options)
        check_setting(index)
        check_setting(pickle.loads(pickle.dumps(index)))


def test_non_redis_defaults_are_quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert not MinHashLSH(num_perm=16, params=(2, 8)).prepickle
        assert not AsyncMinHashLSH(num_perm=16, params=(2, 8)).prepickle
        ensemble = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2)
        assert all(not i.prepickle for part in ensemble.indexes for i in part.values())
