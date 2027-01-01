import pickle
import warnings
from unittest.mock import AsyncMock, Mock, patch

import pytest

from datasketch import MinHash, MinHashLSH, MinHashLSHEnsemble
from datasketch.aio import AsyncMinHashLSH
from test.test_lsh import fake_redis


@pytest.mark.parametrize("cls", [MinHashLSH, AsyncMinHashLSH, MinHashLSHEnsemble])
@pytest.mark.parametrize("options", [{}, {"prepickle": None}, {"prepickle": True}, {"prepickle": False}])
def test_redis_prepickle_warning_and_restore(cls, options):
    backend = "aioredis" if cls is AsyncMinHashLSH else "redis"
    config = {"type": backend, "redis": {}}
    params = {"num_part": 3, "m": 2} if cls is MinHashLSHEnsemble else {"params": (2, 8)}
    expected = options.get("prepickle") is not False

    def check_setting(index):
        if cls is MinHashLSHEnsemble:
            assert all(i.prepickle is expected for part in index.indexes for i in part.values())
        else:
            assert index.prepickle is expected

    with patch("redis.Redis", fake_redis), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        index = cls(num_perm=16, storage_config=config, **params, **options)
        check_setting(index)
        messages = [w for w in caught if w.category is FutureWarning]
        if options.get("prepickle") is None:
            assert len(messages) == 1
            assert "prepickle=True" in str(messages[0].message)
            assert "prepickle=False" in str(messages[0].message)
            assert messages[0].filename == __file__
        else:
            assert not messages
        warnings.simplefilter("error", FutureWarning)
        check_setting(pickle.loads(pickle.dumps(index)))


def test_non_redis_defaults_are_quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert not MinHashLSH(num_perm=16, params=(2, 8)).prepickle
        assert not AsyncMinHashLSH(num_perm=16, params=(2, 8)).prepickle
        ensemble = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2)
        assert all(not i.prepickle for part in ensemble.indexes for i in part.values())


@pytest.mark.asyncio
async def test_implicit_redis_clients_still_decode_existing_keys():
    sketch = MinHash(16)
    sketch.update(b"sample")
    key = "legacy"
    with patch("redis.Redis", fake_redis):
        with pytest.warns(FutureWarning):
            sync = MinHashLSH(num_perm=16, params=(2, 8), storage_config={"type": "redis", "redis": {}})
        sync.insert(key, sketch)
        assert sync.query(sketch) == [key]
        with pytest.warns(FutureWarning):
            ensemble = MinHashLSHEnsemble(
                num_perm=16, num_part=2, m=2, storage_config={"type": "redis", "redis": {}}
            )
        ensemble.index([(key, sketch, 1)])
        assert list(ensemble.query(sketch, 1)) == [key]
    with pytest.warns(FutureWarning):
        index = AsyncMinHashLSH(num_perm=16, params=(2, 8), storage_config={"type": "aioredis", "redis": {}})
    index.hashtables = [Mock(get=AsyncMock(return_value=[pickle.dumps(key)])) for _ in range(index.b)]
    assert await index.query(sketch) == [key]
