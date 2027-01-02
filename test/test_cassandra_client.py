from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datasketch import storage as sync_storage

CassandraClient = getattr(sync_storage, "CassandraClient", None)
CassandraSharedSession = getattr(sync_storage, "CassandraSharedSession", None)

_requires_cassandra = pytest.mark.skipif(
    CassandraClient is None or not hasattr(sync_storage, "c_concurrent"),
    reason="cassandra-driver is required for CassandraClient tests",
)


def _make_client(monkeypatch):
    session = MagicMock()
    session.keyspace = "lsh_test"
    session.execute.return_value = [
        SimpleNamespace(kind="partition_key", position=0, column_name="key"),
        SimpleNamespace(kind="clustering", position=0, column_name="value"),
        SimpleNamespace(kind="clustering", position=1, column_name="ts"),
    ]
    monkeypatch.setattr(CassandraSharedSession, "get_session", classmethod(lambda cls, **kw: session))
    return CassandraClient({"seeds": ["127.0.0.1"], "keyspace": "lsh_test"}, b"bucket_0", buffer_size=4)


@_requires_cassandra
def test_execute_raises_on_write_and_delete_failure(monkeypatch):
    client = _make_client(monkeypatch)

    class WriteTimeoutError(Exception):
        pass

    err = WriteTimeoutError("Cassandra WriteTimeout")
    monkeypatch.setattr(
        sync_storage.c_concurrent,
        "execute_concurrent",
        lambda session, stmts, concurrency: [(False, err)],
    )

    with pytest.raises(WriteTimeoutError, match="Cassandra WriteTimeout"):
        client.insert(b"k1", [b"v1"])

    with pytest.raises(WriteTimeoutError, match="Cassandra WriteTimeout"):
        client.upsert(b"k1", [b"v1"])

    with pytest.raises(WriteTimeoutError, match="Cassandra WriteTimeout"):
        client.delete(b"k1", b"v1")

    with pytest.raises(WriteTimeoutError, match="Cassandra WriteTimeout"):
        client.delete_keys([b"k1"])

    # Non-exception failure payloads are wrapped in RuntimeError with context.
    monkeypatch.setattr(
        sync_storage.c_concurrent,
        "execute_concurrent",
        lambda session, stmts, concurrency: [(False, "write failed")],
    )
    with pytest.raises(RuntimeError, match="write failed"):
        client.insert(b"k1", [b"v1"])


@_requires_cassandra
def test_buffered_execute_raises_and_empty_buffer_is_noop(monkeypatch):
    client = _make_client(monkeypatch)
    calls = []

    def fake_exec(session, stmts, concurrency):
        calls.append(stmts)
        return [(True, None) for _ in stmts]

    monkeypatch.setattr(sync_storage.c_concurrent, "execute_concurrent", fake_exec)

    client.empty_buffer()
    assert calls == []

    class WriteFailure(Exception):
        pass

    def failing_exec(session, stmts, concurrency):
        return [(False, WriteFailure("timeout during flush"))]

    monkeypatch.setattr(sync_storage.c_concurrent, "execute_concurrent", failing_exec)
    client.insert(b"k1", [b"v1"], buffer=True)
    assert calls == []
    with pytest.raises(WriteFailure, match="timeout during flush"):
        client.empty_buffer()


@_requires_cassandra
def test_select_preserves_original_exception(monkeypatch):
    client = _make_client(monkeypatch)

    class ReadTimeoutError(Exception):
        pass

    err = ReadTimeoutError("Cassandra ReadTimeout")
    monkeypatch.setattr(
        sync_storage.c_concurrent,
        "execute_concurrent",
        lambda session, stmts, concurrency: [(False, err)],
    )

    with pytest.raises(ReadTimeoutError, match="Cassandra ReadTimeout"):
        client.select([b"k1"])

    monkeypatch.setattr(
        sync_storage.c_concurrent,
        "execute_concurrent",
        lambda session, stmts, concurrency: [(False, "unexpected error payload")],
    )
    with pytest.raises(RuntimeError, match="unexpected error payload"):
        client.select([b"k1"])


@_requires_cassandra
def test_get_keys_stops_cleanly_at_max_signed_64bit_token(monkeypatch):
    client = _make_client(monkeypatch)
    seen_tokens = []
    pages = [
        [SimpleNamespace(key=b"k1", f_token=-10), SimpleNamespace(key=b"k2", f_token=0)],
        [
            SimpleNamespace(key=b"k3", f_token=CassandraClient.MAX_TOKEN - 1),
            SimpleNamespace(key=b"k_max", f_token=CassandraClient.MAX_TOKEN),
        ],
    ]

    def fake_execute(stmt, params):
        token = params[0]
        assert CassandraClient.MIN_TOKEN <= token <= CassandraClient.MAX_TOKEN
        seen_tokens.append(token)
        return pages.pop(0) if pages else []

    client._session.execute.side_effect = fake_execute

    assert client.get_keys() == {b"k1", b"k2", b"k3", b"k_max"}
    assert seen_tokens == [CassandraClient.MIN_TOKEN, 1]
