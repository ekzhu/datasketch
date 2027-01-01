import binascii
import collections
import itertools
import operator
import os
import random
import string
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict

_DEFAULT_BUFFER_SIZE = 50000
_RANDOM_NAME_LENGTH = 11
_BUCKET_NAME_MARKER = b"bucket"
_BUCKET_NAME_SUFFIX = b"_" + _BUCKET_NAME_MARKER + b"_"
_KEYS_NAME_SUFFIX = b"_keys"
_MONGO_STATUS_FIELDS = frozenset(
    {
        "host",
        "port",
        "db",
        "replica_set",
        "collection_prefix",
        "collection_name",
    }
)
_REDIS_STATUS_FIELDS = frozenset(
    {
        "host",
        "port",
        "db",
        "unix_socket_path",
        "ssl",
    }
)

try:
    import redis
except ImportError:
    redis = None
try:
    import pymongo
except ImportError:
    pymongo = None
try:
    import logging

    import cassandra
    from cassandra import cluster as c_cluster
    from cassandra import concurrent as c_concurrent

    logging.getLogger("cassandra").setLevel(logging.ERROR)
except ImportError:
    cassandra = None
    c_cluster = None
    c_concurrent = None


def _require_driver(tp: str) -> None:
    """Raise if the driver of an optional storage type could not be imported."""
    if {"redis": redis, "cassandra": cassandra, "mongo": pymongo}[tp] is None:
        if tp == "mongo":
            raise ImportError("The mongo driver (pymongo) could not be imported, did you `pip install pymongo`?")
        raise ImportError(f"The {tp} driver could not be imported, did you `pip install datasketch[{tp}]`?")


def ordered_storage(config, name=None) -> "OrderedStorage":
    """Return ordered storage system based on the specified config.

    The canonical example of such a storage container is
    ``defaultdict(list)``. Thus, the return value of this method contains
    keys and values. The values are ordered lists with the last added
    item at the end.

    Args:
        config (dict): Defines the configurations for the storage.
            For in-memory storage, the config ``{'type': 'dict'}`` will
            suffice. For Redis storage, the type should be ``'redis'`` and
            the configurations for the Redis database should be supplied
            under the key ``'redis'``. These parameters should be in a form
            suitable for `redis.Redis`. For synchronous MongoDB storage, the
            type should be ``'mongo'`` with connection settings under
            ``'mongo'``. The parameters may alternatively
            contain references to environment variables, in which case
            literal configuration values should be replaced by dicts of
            the form::

                {"env": "REDIS_HOSTNAME", "default": "localhost"}

            For a full example, see :ref:`minhash_lsh_at_scale`

        name (bytes, optional): A reference name for this storage container.
            For dict-type containers, this is ignored. For Redis containers,
            this name is used to prefix keys pertaining to this storage
            container within the database.

    """
    tp = config["type"]
    if tp == "dict":
        return DictListStorage(config)
    if tp == "redis":
        _require_driver(tp)
        return RedisListStorage(config, name=name)
    if tp == "cassandra":
        _require_driver(tp)
        return CassandraListStorage(config, name=name)
    if tp == "mongo":
        _require_driver(tp)
        return MongoListStorage(config, name=name)
    raise ValueError(f"Unknown storage type: {tp}")


def unordered_storage(config, name=None) -> "UnorderedStorage":
    """Return an unordered storage system based on the specified config.

    The canonical example of such a storage container is
    ``defaultdict(set)``. Thus, the return value of this method contains
    keys and values. The values are unordered sets.

    Args:
        config (dict): Defines the configurations for the storage.
            For in-memory storage, the config ``{'type': 'dict'}`` will
            suffice. For Redis storage, the type should be ``'redis'`` and
            the configurations for the Redis database should be supplied
            under the key ``'redis'``. These parameters should be in a form
            suitable for `redis.Redis`. For synchronous MongoDB storage, the
            type should be ``'mongo'`` with connection settings under
            ``'mongo'``. The parameters may alternatively
            contain references to environment variables, in which case
            literal configuration values should be replaced by dicts of
            the form::

                {"env": "REDIS_HOSTNAME", "default": "localhost"}

            For a full example, see :ref:`minhash_lsh_at_scale`

        name (bytes, optional): A reference name for this storage container.
            For dict-type containers, this is ignored. For Redis containers,
            this name is used to prefix keys pertaining to this storage
            container within the database.

    """
    tp = config["type"]
    if tp == "dict":
        return DictSetStorage(config)
    if tp == "redis":
        _require_driver(tp)
        return RedisSetStorage(config, name=name)
    if tp == "cassandra":
        _require_driver(tp)
        return CassandraSetStorage(config, name=name)
    if tp == "mongo":
        _require_driver(tp)
        return MongoSetStorage(config, name=name)
    raise ValueError(f"Unknown storage type: {tp}")


class Storage(ABC):
    """Base class for key, value containers where the values are sequences."""

    def __getitem__(self, key):
        return self.get(key)

    def __delitem__(self, key):
        return self.remove(key)

    def __len__(self):
        return self.size()

    def __iter__(self):
        for key in self.keys():
            yield key

    def __contains__(self, item):
        return self.has_key(item)

    @abstractmethod
    def keys(self):
        """Return an iterator on keys in storage."""
        return []

    @abstractmethod
    def get(self, key):
        """Get list of values associated with a key.

        Returns empty list ([]) if `key` is not found
        """
        pass

    def getmany(self, *keys):
        return [self.get(key) for key in keys]

    @abstractmethod
    def insert(self, key, *vals, **kwargs):
        """Add `val` to storage against `key`."""
        pass

    @abstractmethod
    def remove(self, *keys, **kwargs):
        """Remove `keys` from storage."""
        pass

    def _clear(self):
        """Remove all keys and their values from this storage container."""
        keys = self.keys()
        if keys:
            self.remove(*keys)

    @abstractmethod
    def remove_val(self, key, val):
        """Remove `val` from list of values under `key`."""
        pass

    @abstractmethod
    def size(self) -> int:
        """Return size of storage with respect to number of keys."""
        pass

    @abstractmethod
    def itemcounts(self, **kwargs) -> dict:
        """Returns the number of items stored under each key."""
        pass

    @abstractmethod
    def has_key(self, key):
        """Determines whether the key is in the storage or not."""
        pass

    @property
    def buffer_size(self) -> int:
        return getattr(self, "_buffer_size", _DEFAULT_BUFFER_SIZE)

    @buffer_size.setter
    def buffer_size(self, value: int):
        self._buffer_size = value

    def status(self):
        return {"keyspace_size": len(self)}

    def empty_buffer(self):
        pass

    def add_to_select_buffer(self, keys):
        """Query keys and add them to internal buffer."""
        if not hasattr(self, "_select_buffer"):
            self._select_buffer = self.getmany(*keys)
        else:
            self._select_buffer.extend(self.getmany(*keys))

    def collect_select_buffer(self):
        """Return buffered query results."""
        if not hasattr(self, "_select_buffer"):
            return []
        buffer = list(self._select_buffer)
        del self._select_buffer[:]
        return buffer


class OrderedStorage(Storage):
    pass


class UnorderedStorage(Storage):
    pass


class DictListStorage(OrderedStorage):
    """A wrapper class around ``defaultdict(list)`` enabling
    it to support an API consistent with `Storage`.
    """

    def __init__(self, config):
        self._dict = defaultdict(list)

    def keys(self):
        return self._dict.keys()

    def get(self, key):
        return self._dict.get(key, [])

    def remove(self, *keys, **kwargs):
        for key in keys:
            del self._dict[key]

    def _clear(self):
        self._dict.clear()

    def remove_val(self, key, val, **kwargs):
        vals = self._dict.get(key)
        if vals is None:
            raise ValueError(f"{val!r} not in storage for key {key!r}")
        vals.remove(val)

    def insert(self, key, *vals, **kwargs):
        self._dict[key].extend(vals)

    def size(self):
        return len(self._dict)

    def itemcounts(self, **kwargs):
        """Returns a dict where the keys are the keys of the container.
        The values are the *lengths* of the value sequences stored
        in this container.
        """
        return {k: len(v) for k, v in self._dict.items()}

    def has_key(self, key):
        return key in self._dict


class DictSetStorage(UnorderedStorage, DictListStorage):
    """A wrapper class around ``defaultdict(set)`` enabling
    it to support an API consistent with `Storage`.
    """

    def __init__(self, config):
        self._dict = defaultdict(set)

    def get(self, key):
        return self._dict.get(key, set())

    def remove(self, *keys, **kwargs):
        for key in keys:
            self._dict.pop(key, None)

    def remove_val(self, key, val, **kwargs):
        # A missing value is no error, as in the Redis and Cassandra storages.
        vals = self._dict.get(key)
        if vals is not None:
            vals.discard(val)

    def insert(self, key, *vals, **kwargs):
        self._dict[key].update(vals)


if cassandra is not None:

    class CassandraSharedSession:
        """Cassandra session shared across all storage instances."""

        __session = None
        __session_buffer = None
        __session_select_buffer = None

        QUERY_CREATE_KEYSPACE = """
            CREATE KEYSPACE IF NOT EXISTS {keyspace}
            WITH replication = {replication}
        """

        QUERY_DROP_KEYSPACE = "DROP KEYSPACE IF EXISTS {}"

        @classmethod
        def get_session(cls, seeds, **kwargs):
            _ = kwargs
            keyspace = kwargs["keyspace"]
            replication = kwargs["replication"]

            if cls.__session is None:
                # Allow dependency injection
                session = kwargs.get("session")
                if session is None:
                    cluster = c_cluster.Cluster(seeds)
                    session = cluster.connect()
                cls.__session = session
            if cls.__session.keyspace != keyspace:
                if kwargs.get("drop_keyspace", False):
                    cls.__session.execute(cls.QUERY_DROP_KEYSPACE.format(keyspace))
                cls.__session.execute(
                    cls.QUERY_CREATE_KEYSPACE.format(
                        keyspace=keyspace,
                        replication=str(replication),
                    )
                )
                cls.__session.set_keyspace(keyspace)
            return cls.__session

        @classmethod
        def get_buffer(cls):
            if cls.__session_buffer is None:
                cls.__session_buffer = []
            return cls.__session_buffer

        @classmethod
        def get_select_buffer(cls):
            if cls.__session_select_buffer is None:
                cls.__session_select_buffer = []
            return cls.__session_select_buffer

    class CassandraClient:
        """Cassandra Client."""

        MIN_TOKEN = -(2**63)

        PAGE_SIZE = 1024

        CONCURRENCY = 100

        QUERY_CREATE_TABLE = """
            CREATE TABLE IF NOT EXISTS {}  (
                key blob,
                value blob,
                ts bigint,
                PRIMARY KEY (key, value)
            ) WITH CLUSTERING ORDER BY (value DESC)
        """

        QUERY_CREATE_ORDERED_TABLE = """
            CREATE TABLE IF NOT EXISTS {}  (
                key blob,
                value blob,
                ts bigint,
                PRIMARY KEY (key, value, ts)
            ) WITH CLUSTERING ORDER BY (value DESC, ts ASC)
        """

        QUERY_GET_TABLE_SCHEMA = """
            SELECT column_name, kind, position
            FROM system_schema.columns
            WHERE keyspace_name = ? AND table_name = ?
        """

        QUERY_DROP_TABLE = "DROP TABLE IF EXISTS {}"

        QUERY_GET_KEYS = """
            SELECT DISTINCT key, TOKEN(key) as f_token
            FROM {}
            WHERE TOKEN(key) >= ? LIMIT ?
        """

        QUERY_GET_COUNTS = """
            SELECT key, COUNT(value) AS count
            FROM {}
            WHERE key = ?
        """

        QUERY_SELECT = """
            SELECT key, value, ts
            FROM {}
            WHERE key = ?
        """

        QUERY_SELECT_ONE = """
            SELECT key, value
            FROM {}
            WHERE key = ? LIMIT 1
        """

        QUERY_DELETE_KEY = """
            DELETE FROM {}
            WHERE key = ?
        """

        QUERY_DELETE_VAL = """
            DELETE FROM {}
            WHERE key = ? AND value  = ?
        """

        QUERY_UPSERT = "INSERT INTO {} (key, value, ts) VALUES (?, ?, 0)"

        QUERY_INSERT = "INSERT INTO {} (key, value, ts) VALUES (?, ?, ?)"

        def __init__(self, cassandra_params, name, buffer_size, storage_kind="ordered"):
            """Constructor.

            :param dict[str, any] cassandra_params: Cassandra parameters
            :param bytes name: the suffix to be used for the table name
            :param int buffer_size: the buffer size
            """
            self._buffer_size = buffer_size
            self.storage_kind = storage_kind
            self._session = CassandraSharedSession.get_session(**cassandra_params)
            # This timestamp generator allows us to sort different values for the same key
            self._ts = c_cluster.MonotonicTimestampGenerator()
            # Each table (hashtable or key table is handled by a different storage; to increase
            # throughput it is possible to share a single buffer so the chances of a flush
            # are increased.
            if cassandra_params.get("shared_buffer", False):
                self._statements_and_parameters = CassandraSharedSession.get_buffer()
                self._select_statements_and_parameters_with_decoders = CassandraSharedSession.get_select_buffer()
            else:
                self._statements_and_parameters = []
                self._select_statements_and_parameters_with_decoders = []
            # Results of buffered selects that this storage has not collected yet
            self._select_results = []

            # Both bucket tables and keys tables use byte strings as keys and values.
            # Since prepickle=False requires bytes, we use one Cassandra table for both types.
            # Keep the historical split for persisted tables. A key table name
            # such as mybucket_keys contains the marker but has no third part.
            parts = name.split(b"_", 2)
            if len(parts) == 3 and _BUCKET_NAME_MARKER in name:
                basename, _, ret = parts
                name = basename + _BUCKET_NAME_SUFFIX + binascii.hexlify(ret)
            table_name = "lsh_" + name.decode("ascii")

            # Drop the table if are instructed to do so
            if cassandra_params.get("drop_tables", False):
                self._session.execute(self.QUERY_DROP_TABLE.format(table_name))
            create_table = self.QUERY_CREATE_ORDERED_TABLE if storage_kind == "ordered" else self.QUERY_CREATE_TABLE
            self._session.execute(create_table.format(table_name))
            self._validate_table_schema(table_name)

            # Prepare all the statements for this table
            self._stmt_insert = self._session.prepare(self.QUERY_INSERT.format(table_name))
            self._stmt_upsert = self._session.prepare(self.QUERY_UPSERT.format(table_name))
            self._stmt_get_keys = self._session.prepare(self.QUERY_GET_KEYS.format(table_name))
            self._stmt_get = self._session.prepare(self.QUERY_SELECT.format(table_name))
            self._stmt_get_one = self._session.prepare(self.QUERY_SELECT_ONE.format(table_name))
            self._stmt_get_count = self._session.prepare(self.QUERY_GET_COUNTS.format(table_name))
            self._stmt_delete_key = self._session.prepare(self.QUERY_DELETE_KEY.format(table_name))
            self._stmt_delete_val = self._session.prepare(self.QUERY_DELETE_VAL.format(table_name))

        def _validate_table_schema(self, table_name):
            """Detect legacy and duplicate-preserving tables without rebuilding them."""
            statement = self._session.prepare(self.QUERY_GET_TABLE_SCHEMA)
            # CREATE TABLE uses an unquoted identifier. The driver already
            # reports the actual keyspace name, including any quoted case.
            rows = self._session.execute(
                statement,
                (self._session.keyspace, table_name.lower()),
            )
            primary_key = {
                (row.kind, row.position): row.column_name
                for row in rows
                if row.kind in ("partition_key", "clustering")
            }
            legacy = {
                ("partition_key", 0): "key",
                ("clustering", 0): "value",
            }
            ordered = {**legacy, ("clustering", 1): "ts"}
            if primary_key == legacy:
                self.schema_version = 1
                if self.storage_kind == "ordered":
                    warnings.warn(
                        "Cassandra ordered table %r uses legacy schema version 1, which collapses duplicate "
                        "values and can leave stale LSH bucket entries on deletion. Rebuild from trusted "
                        "source sketches or records into a fresh basename to preserve duplicates." % table_name,
                        RuntimeWarning,
                        stacklevel=3,
                    )
            elif primary_key == ordered:
                self.schema_version = 2
            else:
                raise RuntimeError(
                    "Cassandra table %r uses an incompatible primary key. "
                    "Expected a legacy (key, value) or ordered (key, value, ts) table." % table_name
                )

        @property
        def buffer_size(self):
            """Get the buffer size.

            :rtype: int
            :return: the buffer size
            """
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            """Set the buffer size and propagate it to the underlying client.

            :param int value: buffer size
            """
            self._buffer_size = value

        @staticmethod
        def split_sequence(iterable, size):
            """Generator to split an iterable in chunks of given size.

            :param iterable iterable: the iterable to split
            :param int size: the size of a chunk
            :rtype: generator[iterable]
            :return: a generator
            """
            iterator = iter(iterable)
            item = list(itertools.islice(iterator, size))
            while item:
                yield item
                item = list(itertools.islice(iterator, size))

        def _select(self, statements_and_parameters):
            """Execute a list of statements and parameters returning data.

            :param iterable[tuple] statements_and_parameters: list of statements and parameters
            :rtype: list[Row]
            :return: the rows matching the queries
            """
            ret = []
            size = self.CONCURRENCY
            for sub_sequence in CassandraClient.split_sequence(statements_and_parameters, size):
                results = c_concurrent.execute_concurrent(
                    self._session,
                    sub_sequence,
                    concurrency=size,
                )
                for result in results:
                    success, rows = result
                    if success:
                        ret.append(rows)
                    else:
                        raise RuntimeError
            return ret

        def _execute(self, statements_and_parameters):
            """Execute a list of statements and parameters NOT returning data.

            :param iterable[tuple] statements_and_parameters: list of statements and parameters
            """
            size = self.CONCURRENCY
            for sub_sequence in CassandraClient.split_sequence(statements_and_parameters, size):
                c_concurrent.execute_concurrent(
                    self._session,
                    sub_sequence,
                    concurrency=size,
                )

        def _buffer(self, statements_and_parameters):
            """Buffer (and execute) statements and parameters NOT returning data.

            :param iterable[tuple] statements_and_parameters: list of statements and parameters
            """
            self._statements_and_parameters.extend(statements_and_parameters)
            if len(self._statements_and_parameters) >= self._buffer_size:
                self.empty_buffer()

        def empty_buffer(self):
            """Empty the buffer of statements and parameters."""
            # copy the underlying list in a python2/3 compatible way
            buffer = list(self._statements_and_parameters)
            # delete the actual elements in a python2/3 compatible way
            del self._statements_and_parameters[:]
            self._execute(buffer)

        def insert(self, key, vals, buffer=False):
            """Insert an iterable of values with the same key.

            :param byte|str key: the key
            :param iterable[byte|str] vals: the iterable of values
            :param boolean buffer: whether the insert statements should be buffered
            """
            statements_and_parameters = [(self._stmt_insert, (key, val, self._ts())) for val in vals]
            if buffer:
                self._buffer(statements_and_parameters)
            else:
                self._execute(statements_and_parameters)

        def upsert(self, key, vals, buffer=False):
            """Upsert an iterable of values with the same key.

            Note: this is used when treating a Cassandra partition as a set. Since we upsert data
                we never store duplicates. In this case the timestamp loses its meaning as we
                are not interested in sorting records anymore (it is a set after all) and we can
                safely overwrite every time we are storing a duplicate.

            :param byte|str key: the key
            :param iterable[byte|str] vals: the iterable of values
            :param boolean buffer: whether the upsert statements should be buffered
            """
            # The timestamp is part of the primary key so ordered storage can
            # preserve duplicates. Sets use the fixed timestamp in
            # QUERY_UPSERT, making repeated (key, value) inserts idempotent.
            statements_and_parameters = [(self._stmt_upsert, (key, val)) for val in vals]
            if buffer:
                self._buffer(statements_and_parameters)
            else:
                self._execute(statements_and_parameters)

        def delete_keys(self, keys, buffer=False):
            """Delete a key (and all its values).

            :param iterable[byte|str] keys: the key
            :param boolean buffer: whether the delete statements should be buffered
            """
            statements_and_parameters = [(self._stmt_delete_key, (key,)) for key in keys]
            if buffer:
                self._buffer(statements_and_parameters)
            else:
                self._execute(statements_and_parameters)

        def delete(self, key, val, buffer=False):
            """Delete a value from a key.

            :param byte|str key: the key
            :param byte|str val: the value
            :param boolean buffer: whether the delete statement should be buffered
            """
            statements_and_parameters = [(self._stmt_delete_val, (key, val))]
            if buffer:
                self._buffer(statements_and_parameters)
            else:
                self._execute(statements_and_parameters)

        def get_keys(self):
            """Get all the keys.

            Note: selecting all keys in Cassandra via "SELECT DISTINCT key FROM table" is bound to
                time out since all nodes need to be contacted. To avoid this, we paginate through
                all keys using the TOKEN function. In this way we issue several different queries
                which alone can not time out.

            :rtype: set[byte|str]
            :return: the set of all keys
            """
            min_token = self.MIN_TOKEN
            keys = set([])
            while True:
                rows = self._session.execute(self._stmt_get_keys, (min_token, self.PAGE_SIZE))
                if not rows:
                    break
                for r in rows:
                    keys.add(r.key)
                    min_token = r.f_token + 1
            return keys

        def add_to_select_buffer(self, keys):
            """Buffer query statements and parameters with decoders to be used on returned data.

            :param iterable[byte|str] keys: the keys
            """
            statements_and_parameters_with_decoders = [
                ((self._stmt_get, (key,)), (lambda x: x, lambda x: x), self._select_results) for key in keys
            ]
            self._select_statements_and_parameters_with_decoders.extend(statements_and_parameters_with_decoders)

        def collect_select_buffer(self):
            """Perform buffered select queries.

            Note: a shared buffer also contains the queries of other storages. They run in the
                same batch and their results are kept until the other storages collect them.

            :return: list of list of query results
            """
            # copy the underlying list in a python2/3 compatible way
            buffer = list(self._select_statements_and_parameters_with_decoders)
            # delete the actual elements in a python2/3 compatible way
            del self._select_statements_and_parameters_with_decoders[:]

            query_results = self._select(statement for statement, _, _ in buffer)
            for rows, (_, (_key_decoder, val_decoder), results) in zip(query_results, buffer):
                values = []
                for row in rows:
                    values.append((val_decoder(row.value), row.ts))
                results.append([x[0] for x in sorted(values, key=operator.itemgetter(1))])
            ret = list(self._select_results)
            del self._select_results[:]
            return ret

        def select(self, keys):
            """Select all values for the given keys.

            :param iterable[byte|str] keys: the keys
            :rtype: dict[byte|str,list[byte|str]
            :return: a dictionary of lists
            """
            statements_and_parameters = [(self._stmt_get, (key,)) for key in keys]
            ret = collections.defaultdict(list)
            for rows in self._select(statements_and_parameters):
                for row in rows:
                    ret[row.key].append((row.value, row.ts))
            return {k: [x[0] for x in sorted(v, key=operator.itemgetter(1))] for k, v in ret.items()}

        def select_count(self, keys):
            """Count the values for each of the provided keys.

            :param iterable[byte|str] keys: list of keys
            :rtype: dict[byte|str,int]
            :return: the number of values per key
            """
            statements_and_parameters = [(self._stmt_get_count, (key,)) for key in keys]
            return {row.key: row.count for rows in self._select(statements_and_parameters) for row in rows}

        def one(self, key):
            """Select one single value of the given key.

            :param byte|str key: the key
            :rtype: byte|str|None
            :return: a single value for that key or None if the key does not exist
            """
            rows = self._session.execute(self._stmt_get_one, (key,))
            if rows:
                row = next(iter(rows))
                return row.value
            return None

    class CassandraStorage:
        """Storage implementation using Cassandra.

        Note: like other implementations, each storage has its own client. Unlike other
            implementations, all storage instances share one session and can potentially share the
            same buffer.
        """

        DEFAULT_BUFFER_SIZE = 5000
        _storage_kind = "ordered"

        def __init__(self, config, name=None, buffer_size=None):
            """Constructor.

            :param dict[str, any] config: configuration following the following format:
                {
                    'basename': b'test',
                    'type': 'cassandra',
                    'cassandra': {
                        'seeds': ['127.0.0.1'],
                        'keyspace': 'lsh_test',
                        'replication': {
                            'class': 'SimpleStrategy',
                            'replication_factor': '1'
                        },
                        'drop_keyspace': True,
                        'drop_tables': True,
                        'shared_buffer': False,
                    }
                }
            :param bytes name: the name
            :param int buffer_size: the buffer size
            """
            self._config = self._copy_settings(config)
            if buffer_size is None:
                buffer_size = CassandraStorage.DEFAULT_BUFFER_SIZE
            cassandra_param = self._parse_config(self._config["cassandra"])
            if not name:
                name = _random_name(_RANDOM_NAME_LENGTH)
            elif isinstance(name, str):
                name = name.encode("utf-8")
            self._name = name
            self._buffer_size = buffer_size
            self._client = CassandraClient(cassandra_param, self._name, self._buffer_size, self._storage_kind)

        @staticmethod
        def _copy_settings(settings):
            if isinstance(settings, dict):
                return {key: CassandraStorage._copy_settings(value) for key, value in settings.items()}
            if isinstance(settings, list):
                return [CassandraStorage._copy_settings(item) for item in settings]
            return settings

        @classmethod
        def _parse_config(cls, config):
            """Parse a configuration dictionary, optionally fetching data from env variables.

            :param dict[str, any] config: the configuration
            :rtype: dict[str, str]
            :return: the parse configuration
            """
            cfg = {}
            for key, value in config.items():
                if isinstance(value, dict) and "env" in value:
                    value = os.getenv(value["env"], value.get("default", None))
                cfg[key] = value
            return cfg

        @property
        def buffer_size(self):
            """Get the buffer size.

            :rtype: int
            :return: the buffer size
            """
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            """Set the buffer size and propagate it to the underlying client.

            :param int value: buffer size
            """
            self._buffer_size = value
            self._client.buffer_size = value

        def __getstate__(self):
            """Get a pickable state by removing unpickable objects.

            :rtype: dict[str, any]
            :return: the state
            """
            state = self.__dict__.copy()
            state.pop("_client")
            return state

        def __setstate__(self, state):
            """Set the state by reconnecting ephemeral objects.

            :param dict[str, any] state: the state to restore
            """
            self.__dict__ = state
            self.__init__(self._config, name=self._name, buffer_size=self._buffer_size)

    class CassandraListStorage(CassandraStorage, OrderedStorage):  # CassandraStorage overrides defaults of Storage
        """OrderedStorage storage implementation using Cassandra as backend.

        Note: Since we need to (i) select and delete values by both 'key' and by 'key and value',
            and (ii) allow duplicate values, we store a monotonically increasing timestamp as
            additional value.
        """

        def keys(self):
            """Implement interface."""
            return self._client.get_keys()

        def get(self, key):
            """Implement interface."""
            return self._client.select([key]).get(key, [])

        def getmany(self, *keys):
            """Implement interface."""
            if not keys:
                return []
            values = self._client.select(keys)
            return [values.get(key, []) for key in keys]

        def add_to_select_buffer(self, keys):
            """Implement interface."""
            self._client.add_to_select_buffer(keys)

        def collect_select_buffer(self):
            """Implement interface."""
            return self._client.collect_select_buffer()

        def insert(self, key, *vals, **kwargs):
            """Implement interface."""
            buffer = kwargs.pop("buffer", False)
            self._client.insert(key, vals, buffer)

        def remove(self, *keys, **kwargs):
            """Implement interface."""
            buffer = kwargs.pop("buffer", False)
            self._client.delete_keys(keys, buffer)

        def remove_val(self, key, val, **kwargs):
            """Implement interface."""
            buffer = kwargs.pop("buffer", False)
            self._client.delete(key, val, buffer)

        def size(self):
            """Implement interface."""
            return len(self.keys())

        def itemcounts(self):
            """Implement interface."""
            return self._client.select_count(self.keys())

        def has_key(self, key):
            """Implement interface."""
            return self._client.one(key) is not None

        def empty_buffer(self):
            """Implement interface."""
            self._client.empty_buffer()

    class CassandraSetStorage(UnorderedStorage, CassandraListStorage):
        """OrderedStorage storage implementation using Cassandra as backend.

        Note: since we are not interested in keeping duplicates or ordered data, we upsert the data
            ignoring what the timestamp actually means.
        """

        _storage_kind = "unordered"

        def get(self, key):
            """Implement interface and override super-class."""
            return set(super(CassandraSetStorage, self).get(key))

        def getmany(self, *keys):
            """Implement interface."""
            if not keys:
                return []
            values = self._client.select(keys)
            return [set(values.get(key, ())) for key in keys]

        def insert(self, key, *vals, **kwargs):
            """Implement interface and override super-class."""
            buffer = kwargs.pop("buffer", False)
            self._client.upsert(key, vals, buffer)


if pymongo is not None:

    def _remove_list_val(collection, key, val):
        """Remove one occurrence of ``val`` from ``key`` and drop empty docs."""
        doc = collection.find_one({"key": key, "vals": val})
        if doc is None:
            return
        vals = list(doc["vals"])
        vals.remove(val)
        if vals:
            collection.update_one({"_id": doc["_id"]}, {"$set": {"vals": vals}})
        else:
            collection.delete_one({"_id": doc["_id"]})

    class MongoBuffer:
        """FIFO batching buffer for synchronous MongoDB storage operations."""

        def __init__(self, collection, buffer_size):
            self._collection = collection
            self._buffer_size = buffer_size
            self._pending_op = None
            self._stack = []

        @property
        def buffer_size(self):
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            self._buffer_size = value

        def queue(self, op, item):
            # Flush on operation changes to preserve causal order across mixed writes.
            if self._pending_op is not None and (self._pending_op != op or len(self._stack) >= self._buffer_size):
                self.flush()
            self._pending_op = op
            self._stack.append(item)

        def flush(self):
            if self._pending_op is None or not self._stack:
                return
            op = self._pending_op
            batch = self._stack
            self._pending_op = None
            self._stack = []
            if op == "insert_list":
                self._collection.insert_many(batch, ordered=True)
            elif op == "insert_set":
                self._collection.bulk_write(
                    [
                        pymongo.UpdateOne(
                            {"key": key, "vals": val},
                            {"$setOnInsert": {"key": key, "vals": val}},
                            upsert=True,
                        )
                        for key, val in batch
                    ],
                    ordered=False,
                )
            elif op == "delete_by_key":
                self._collection.delete_many({"key": {"$in": batch}})
            elif op == "delete_set_val":
                self._collection.bulk_write(
                    [pymongo.DeleteMany({"key": key, "vals": val}) for key, val in batch],
                    ordered=False,
                )
            elif op == "delete_list_val":
                for key, val in batch:
                    _remove_list_val(self._collection, key, val)

    def _copy_settings(settings):
        """Copy nested dicts. Other values, such as event listeners, are shared because some cannot be copied."""
        return {key: _copy_settings(value) if isinstance(value, dict) else value for key, value in settings.items()}

    class MongoStorage:
        """Base class for synchronous MongoDB-based storage containers.

        Args:
            config (dict): MongoDB storage configuration of the form::

                storage_config = {
                    "type": "mongo",
                    "mongo": {"host": "localhost", "port": 27017, "db": "lsh_test"},
                }

                Values may refer to environment variables with dicts of the form
                ``{"env": "MONGO_HOSTNAME", "default": "localhost"}``.

            name (bytes or str, optional): Reference name used to form the
                collection name. Defaults to a random ASCII string.

        """

        DEFAULT_BUFFER_SIZE = 1000

        def __init__(self, config, name=None):
            if config["type"] != "mongo":
                raise ValueError(f"Storage type <{config['type']}> not supported")
            # Pickling stores these settings, so later changes by the caller must not reach them.
            self._config = _copy_settings(config)
            self._mongo_param = self._parse_config(self._config["mongo"])

            if name is None:
                self._name = _random_name(_RANDOM_NAME_LENGTH).decode("utf-8")
            elif isinstance(name, bytes):
                self._name = name.decode("utf-8")
            else:
                self._name = name

            if "collection_name" in self.mongo_param:
                self._collection_name = self.mongo_param["collection_name"]
            elif "collection_prefix" in self.mongo_param:
                self._collection_name = self.mongo_param["collection_prefix"] + self._name
            else:
                self._collection_name = "lsh_" + self._name

            db_lsh = self.mongo_param.get("db", "db_0")
            if "url" in self.mongo_param:
                dsn = self.mongo_param["url"]
            elif "replica_set" in self.mongo_param:
                dsn = "mongodb://{replica_set_nodes}/?replicaSet={replica_set}".format(**self.mongo_param)
            elif "username" in self.mongo_param or "password" in self.mongo_param:
                dsn = "mongodb://{username}:{password}@{host}:{port}".format(**self.mongo_param)
            else:
                dsn = "mongodb://{host}:{port}".format(**self.mongo_param)

            additional_args = self.mongo_param.get("args", {})

            self._buffer_size = self.DEFAULT_BUFFER_SIZE
            self._mongo_client = pymongo.MongoClient(dsn, **additional_args)
            try:
                self._collection = self._mongo_client.get_default_database(db_lsh).get_collection(self._collection_name)
                self._collection.create_index("key")
            except BaseException:
                self._mongo_client.close()
                raise
            self._buffer = MongoBuffer(self._collection, self._buffer_size)

        def close(self):
            """Flush pending buffered operations and close the MongoDB client."""
            try:
                self._buffer.flush()
            finally:
                self._mongo_client.close()

        @property
        def buffer_size(self):
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            self._buffer_size = value
            self._buffer.buffer_size = value

        @property
        def mongo_param(self):
            return self._mongo_param

        @staticmethod
        def _parse_config(config):
            cfg = {}
            for key, value in config.items():
                if isinstance(value, dict) and "env" in value:
                    value = os.getenv(value["env"], value.get("default", None))
                cfg[key] = value
            return cfg

        def __getstate__(self):
            state = self.__dict__.copy()
            state.pop("_mongo_client", None)
            state.pop("_collection", None)
            state.pop("_buffer", None)
            return state

        def __setstate__(self, state):
            self.__dict__ = state
            buffer_size = state.get("_buffer_size", self.DEFAULT_BUFFER_SIZE)
            self.__init__(self._config, name=self._name)
            self.buffer_size = buffer_size

    class MongoListStorage(MongoStorage, OrderedStorage):  # MongoStorage overrides defaults of Storage
        """Ordered storage implementation backed by synchronous PyMongo."""

        def _clear(self):
            if "collection_name" in self.mongo_param:
                raise ValueError("Cannot isolate an index with a fixed collection_name")
            self._collection.delete_many({})

        def keys(self):
            with self._collection.aggregate([{"$group": {"_id": "$key"}}]) as cursor:
                return [doc["_id"] for doc in cursor]

        def get(self, key):
            with self._collection.find(filter={"key": key}, projection={"_id": False, "key": False}) as cursor:
                return list(itertools.chain.from_iterable(doc["vals"] for doc in cursor))

        def getmany(self, *keys):
            if not keys:
                return []
            grouped = defaultdict(list)
            with self._collection.find(filter={"key": {"$in": list(keys)}}, projection={"_id": False}) as cursor:
                for doc in cursor:
                    grouped[doc["key"]].extend(doc["vals"])
            return [list(grouped.get(key, ())) for key in keys]

        def insert(self, key, *vals, **kwargs):
            buffer = kwargs.pop("buffer", False)
            doc = {"key": key, "vals": list(vals)}
            if buffer:
                self._buffer.queue("insert_list", doc)
            else:
                self._collection.insert_one(doc)

        def remove(self, *keys, **kwargs):
            if not keys:
                return
            buffer = kwargs.pop("buffer", False)
            if buffer:
                for key in keys:
                    self._buffer.queue("delete_by_key", key)
            else:
                self._collection.delete_many({"key": {"$in": list(keys)}})

        def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            if buffer:
                self._buffer.queue("delete_list_val", (key, val))
            else:
                _remove_list_val(self._collection, key, val)

        def size(self):
            with self._collection.aggregate([{"$group": {"_id": "$key"}}, {"$count": "count"}]) as cursor:
                result = next(cursor, None)
            return result["count"] if result is not None else 0

        def itemcounts(self):
            with self._collection.aggregate(
                [{"$group": {"_id": "$key", "count": {"$sum": {"$size": "$vals"}}}}]
            ) as cursor:
                return {doc["_id"]: doc["count"] for doc in cursor}

        def has_key(self, key):
            return self._collection.find_one({"key": key}, projection={"_id": True}) is not None

        def status(self):
            status = self._parse_config(
                {key: value for key, value in self._config["mongo"].items() if key in _MONGO_STATUS_FIELDS}
            )
            status.update(Storage.status(self))
            return status

        def empty_buffer(self):
            self._buffer.flush()

    class MongoSetStorage(UnorderedStorage, MongoListStorage):
        """Unordered set storage implementation backed by synchronous PyMongo."""

        def get(self, key):
            with self._collection.find(filter={"key": key}, projection={"_id": False, "key": False}) as cursor:
                return {doc["vals"] for doc in cursor}

        def getmany(self, *keys):
            if not keys:
                return []
            grouped = defaultdict(set)
            with self._collection.find(filter={"key": {"$in": list(keys)}}, projection={"_id": False}) as cursor:
                for doc in cursor:
                    grouped[doc["key"]].add(doc["vals"])
            return [set(grouped.get(key, ())) for key in keys]

        def insert(self, key, *vals, **kwargs):
            if not vals:
                return
            buffer = kwargs.pop("buffer", False)
            if buffer:
                for val in vals:
                    self._buffer.queue("insert_set", (key, val))
            elif len(vals) == 1:
                self._collection.update_one(
                    {"key": key, "vals": vals[0]},
                    {"$setOnInsert": {"key": key, "vals": vals[0]}},
                    upsert=True,
                )
            else:
                self._collection.bulk_write(
                    [
                        pymongo.UpdateOne(
                            {"key": key, "vals": val},
                            {"$setOnInsert": {"key": key, "vals": val}},
                            upsert=True,
                        )
                        for val in vals
                    ],
                    ordered=False,
                )

        def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            if buffer:
                self._buffer.queue("delete_set_val", (key, val))
            else:
                self._collection.delete_many({"key": key, "vals": val})

        def itemcounts(self):
            with self._collection.aggregate([{"$group": {"_id": "$key", "count": {"$sum": 1}}}]) as cursor:
                return {doc["_id"]: doc["count"] for doc in cursor}


if redis is not None:

    class RedisBuffer(redis.client.Pipeline):
        """A bufferized version of `redis.pipeline.Pipeline`.

        The only difference from the conventional pipeline object is the
        ``_buffer_size``. Once the buffer is longer than the buffer size,
        the pipeline is automatically executed, and the buffer cleared.
        """

        def __init__(self, connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
            self._buffer_size = buffer_size
            super(RedisBuffer, self).__init__(connection_pool, response_callbacks, transaction, shard_hint=shard_hint)

        @property
        def buffer_size(self):
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            self._buffer_size = value

        def execute_command(self, *args, **kwargs):
            if len(self.command_stack) >= self._buffer_size:
                self.execute()
            super(RedisBuffer, self).execute_command(*args, **kwargs)

    class RedisStorage:
        """Base class for Redis-based storage containers.

        Args:
            config (dict): Redis storage units require a configuration
                of the form::

                    storage_config = {
                        "type": "redis",
                        "redis": {"host": "localhost", "port": 6379},
                        "redis_buffer": {"transaction": True},
                    }

                one can refer to system environment variables via::

                    storage_config={
                        'type': 'redis',
                        'redis': {
                            'host': {'env': 'REDIS_HOSTNAME',
                                     'default':'localhost'},
                            'port': 6379}
                        },
                        'redis_buffer': {'transaction': True}
                    }

            name (bytes, optional): A prefix to namespace all keys in
                the database pertaining to this storage container.
                If None, a random name will be chosen.

        """

        def __init__(self, config, name=None):
            self.config = config
            self._buffer_size = _DEFAULT_BUFFER_SIZE
            redis_param = self._parse_config(self.config["redis"])
            self._redis = redis.Redis(**redis_param)
            redis_buffer_param = self._parse_config(self.config.get("redis_buffer", {}))
            self._buffer = RedisBuffer(
                self._redis.connection_pool,
                self._redis.response_callbacks,
                transaction=redis_buffer_param.get("transaction", True),
                buffer_size=self._buffer_size,
            )
            if name is None:
                name = _random_name(_RANDOM_NAME_LENGTH)
            self._name = name

        @property
        def buffer_size(self):
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            self._buffer_size = value
            self._buffer.buffer_size = value

        # In a pipeline the client cannot inspect the list or set until after the
        # flush. Remove its directory entry in the same Redis operation.
        _REMOVE_LIST_VALUE = """
            redis.call('LREM', KEYS[1], 1, ARGV[1])
            if redis.call('EXISTS', KEYS[1]) == 0 then
                redis.call('HDEL', KEYS[2], ARGV[2])
            end
        """
        _REMOVE_SET_VALUE = """
            redis.call('SREM', KEYS[1], ARGV[1])
            if redis.call('EXISTS', KEYS[1]) == 0 then
                redis.call('HDEL', KEYS[2], ARGV[2])
            end
        """

        def redis_key(self, key):
            if isinstance(key, str):
                key = key.encode("utf8")
            return self._name + key

        def _parse_config(self, config):
            cfg = {}
            for key, value in config.items():
                # If the value is a plain str, we will use the value
                # If the value is a dict, we will extract the name of an environment
                # variable stored under 'env' and optionally a default, stored under
                # 'default'.
                # (This is useful if the database relocates to a different host
                # during the lifetime of the LSH object)
                if isinstance(value, dict) and "env" in value:
                    value = os.getenv(value["env"], value.get("default", None))
                cfg[key] = value
            return cfg

        def _close_client(self, client):
            close = getattr(client, "close", None)
            if callable(close):
                close()
                return
            if "connection_pool" in self.config.get("redis", {}):
                return
            pool = getattr(client, "connection_pool", None)
            disconnect = getattr(pool, "disconnect", None)
            if callable(disconnect):
                disconnect()

        def __getstate__(self):
            state = self.__dict__.copy()
            # We cannot pickle the connection objects, they get recreated
            # upon unpickling
            state.pop("_redis")
            state.pop("_buffer")
            return state

        def __setstate__(self, state):
            self.__dict__ = state
            buffer_size = state.get("_buffer_size", _DEFAULT_BUFFER_SIZE)
            # Reconnect here
            self.__init__(self.config, name=self._name)
            self.buffer_size = buffer_size

    class RedisListStorage(RedisStorage, OrderedStorage):  # RedisStorage overrides defaults of Storage
        def __init__(self, config, name=None):
            RedisStorage.__init__(self, config, name=name)

        def keys(self):
            return self._redis.hkeys(self._name)

        def redis_keys(self):
            return self._redis.hvals(self._name)

        def _clear(self):
            pool = self._redis.connection_pool
            if not getattr(pool, "connection_kwargs", {}).get("decode_responses"):
                self._clear_keys(self._redis)
                return

            # A text decoder can lose information in binary bucket or item keys.
            options = {**pool.connection_kwargs, "decode_responses": False}
            binary_pool = redis.ConnectionPool(connection_class=pool.connection_class, **options)
            try:
                self._clear_keys(redis.Redis(connection_pool=binary_pool))
            finally:
                binary_pool.disconnect()

        def _clear_keys(self, client):
            # Keep the directory until all its child keys are deleted so an
            # interrupted clear can be retried without leaving orphaned data.
            cursor = 0
            while True:
                cursor, entries = client.hscan(self._name, cursor=cursor, count=self.buffer_size)
                if entries:
                    client.delete(*(self.redis_key(key) for key in entries))
                if cursor == 0:
                    break
            client.delete(self._name)

        def status(self):
            status = self._parse_config(
                {key: value for key, value in self.config["redis"].items() if key in _REDIS_STATUS_FIELDS}
            )
            status.update(Storage.status(self))
            return status

        def get(self, key):
            return self._get_items(self._redis, self.redis_key(key))

        def getmany(self, *keys):
            pipe = self._redis.pipeline()
            pipe.multi()
            for key in keys:
                self._get_items(pipe, self.redis_key(key))
            return pipe.execute()

        @staticmethod
        def _get_items(r, k):
            return r.lrange(k, 0, -1)

        def remove(self, *keys, **kwargs):
            buffer = kwargs.pop("buffer", False)
            if buffer:
                self._remove(self._buffer, *keys)
            else:
                self._remove(self._redis, *keys)

        def _remove(self, r, *keys):
            r.hdel(self._name, *keys)
            r.delete(*[self.redis_key(key) for key in keys])

        def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            redis_key = self.redis_key(key)
            if buffer:
                self._buffer.eval(self._REMOVE_LIST_VALUE, 2, redis_key, self._name, val, key)
            else:
                self._redis.lrem(redis_key, 1, val)
                if not self._redis.exists(redis_key):
                    self._redis.hdel(self._name, key)

        def insert(self, key, *vals, **kwargs):
            # Using buffer=True outside of an `insertion_session`
            # could lead to inconsistencies, because those
            # insertion will not be processed until the
            # buffer is cleared
            buffer = kwargs.pop("buffer", False)
            if buffer:
                self._insert(self._buffer, key, *vals)
            else:
                self._insert(self._redis, key, *vals)

        def _insert(self, r, key, *values):
            redis_key = self.redis_key(key)
            r.hset(self._name, key, redis_key)
            r.rpush(redis_key, *values)

        def size(self):
            return self._redis.hlen(self._name)

        def itemcounts(self):
            pipe = self._redis.pipeline()
            pipe.multi()
            ks = self.keys()
            for k in ks:
                self._get_len(pipe, self.redis_key(k))
            return dict(zip(ks, pipe.execute()))

        @staticmethod
        def _get_len(r, k):
            return r.llen(k)

        def has_key(self, key):
            return self._redis.hexists(self._name, key)

        def empty_buffer(self):
            self._buffer.execute()
            # To avoid broken pipes, recreate the connection
            # objects upon emptying the buffer
            self._close_client(self._redis)
            buffer_size = self._buffer_size
            self.__init__(self.config, name=self._name)
            # __init__ resets the buffer size, so keep the configured size.
            self.buffer_size = buffer_size

    class RedisSetStorage(UnorderedStorage, RedisListStorage):
        def __init__(self, config, name=None):
            RedisListStorage.__init__(self, config, name=name)

        @staticmethod
        def _get_items(r, k):
            return r.smembers(k)

        def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            redis_key = self.redis_key(key)
            if buffer:
                self._buffer.eval(self._REMOVE_SET_VALUE, 2, redis_key, self._name, val, key)
            else:
                self._redis.srem(redis_key, val)
                if not self._redis.exists(redis_key):
                    self._redis.hdel(self._name, key)

        def _insert(self, r, key, *values):
            redis_key = self.redis_key(key)
            r.hset(self._name, key, redis_key)
            r.sadd(redis_key, *values)

        @staticmethod
        def _get_len(r, k):
            return r.scard(k)


def _random_name(length):
    # For use with Redis, we return bytes
    return "".join(random.choice(string.ascii_lowercase) for _ in range(length)).encode("utf8")
