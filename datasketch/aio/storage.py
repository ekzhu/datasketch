"""Async storage backends for MinHash LSH.

This module provides async storage implementations for use with AsyncMinHashLSH:
- AsyncMongoListStorage / AsyncMongoSetStorage: MongoDB storage via PyMongo Async
- AsyncRedisListStorage / AsyncRedisSetStorage: Redis storage via redis.asyncio
"""

import asyncio
import os
from abc import ABCMeta
from itertools import chain

from datasketch.storage import (
    _DEFAULT_BUFFER_SIZE,
    _MONGO_STATUS_FIELDS,
    _RANDOM_NAME_LENGTH,
    _REDIS_STATUS_FIELDS,
    OrderedStorage,
    UnorderedStorage,
    _random_name,
)

# RedisStorage is only available when redis package is installed (optional dependency)
# Import it conditionally to avoid ImportError when redis is not installed
try:
    from datasketch.storage import RedisStorage
except ImportError:
    RedisStorage = None

ABC = ABCMeta("ABC", (object,), {})

_MIN_PYMONGO_VERSION = (4, 13)


def _supports_pymongo_async(pymongo_mod) -> bool:
    if not hasattr(pymongo_mod, "AsyncMongoClient"):
        return False
    version_tuple = getattr(pymongo_mod, "version_tuple", None)
    if not isinstance(version_tuple, tuple) or len(version_tuple) < 2:
        return False
    major, minor = version_tuple[0], version_tuple[1]
    if type(major) is not int or type(minor) is not int:
        return False
    if (major, minor) != _MIN_PYMONGO_VERSION:
        return (major, minor) > _MIN_PYMONGO_VERSION
    # For 4.13.x, accept final/patch/post releases and reject 4.13.0 pre-releases.
    patch = version_tuple[2] if len(version_tuple) > 2 else 0
    rest = version_tuple[3] if len(version_tuple) > 3 else ""
    if type(patch) is not int:
        return False
    return patch > 0 or not rest or (isinstance(rest, str) and rest.lstrip(".").startswith("post"))


try:
    import pymongo

    # AsyncMongoClient became generally available in PyMongo 4.13.
    if not _supports_pymongo_async(pymongo):
        pymongo = None
except ImportError:
    pymongo = None

try:
    import redis.asyncio as redis

    # Redis.aclose() was added in redis-py 5.0.1.
    if not hasattr(redis.Redis, "aclose"):
        redis = None
except ImportError:
    redis = None


__all__ = [
    "async_ordered_storage",
    "async_unordered_storage",
]


async def _create_key_index(storage):
    """Wait for the index of a MongoDB storage. Close the storage on failure."""
    try:
        await storage._collection.create_index("key", background=True)
    except BaseException:
        await storage.close()
        raise
    return storage


async def async_ordered_storage(config, name=None):
    tp = config["type"]
    if tp == "aiomongo":
        if pymongo is None:
            raise RuntimeError("The aiomongo storage requires pymongo 4.13 or newer")
        return await _create_key_index(AsyncMongoListStorage(config, name=name))
    if tp == "aioredis":
        if redis is None:
            raise RuntimeError("The aioredis storage requires redis-py 5.0.1 or newer")
        return AsyncRedisListStorage(config, name=name)
    raise ValueError('Unknown config ["type"]')


async def async_unordered_storage(config, name=None):
    tp = config["type"]
    if tp == "aiomongo":
        if pymongo is None:
            raise RuntimeError("The aiomongo storage requires pymongo 4.13 or newer")
        return await _create_key_index(AsyncMongoSetStorage(config, name=name))
    if tp == "aioredis":
        if redis is None:
            raise RuntimeError("The aioredis storage requires redis-py 5.0.1 or newer")
        return AsyncRedisSetStorage(config, name=name)
    raise ValueError('Unknown config ["type"]')


if pymongo is not None:

    class AsyncMongoBuffer:
        def __init__(self, aio_mongo_collection, batch_size):
            self._batch_size = batch_size
            self._insert_documents_stack = []
            self._delete_by_key_documents_stack = []
            self._delete_by_val_documents_stack = []
            self._mongo_coll = aio_mongo_collection

        @property
        def batch_size(self):
            return self._batch_size

        @batch_size.setter
        def batch_size(self, value):
            self._batch_size = value

        async def execute_command(self, **kwargs):
            command = kwargs.pop("command")
            if command == "insert":
                if len(self._insert_documents_stack) >= self.batch_size:
                    await self.execute(command)
                self._insert_documents_stack.append(kwargs["obj"])
            elif command == "delete_by_key":
                if len(self._delete_by_key_documents_stack) >= self.batch_size:
                    await self.execute(command)
                self._delete_by_key_documents_stack.append(kwargs["key"])
            elif command == "delete_by_val":
                if len(self._delete_by_val_documents_stack) >= self.batch_size:
                    await self.execute(command)
                self._delete_by_val_documents_stack.append(kwargs["val"])

        async def execute(self, command):
            if command == "insert" and self._insert_documents_stack:
                buffer = self._insert_documents_stack
                self._insert_documents_stack = []
                await self._mongo_coll.insert_many(buffer, ordered=False)
            elif command == "delete_by_key" and self._delete_by_key_documents_stack:
                buffer = self._delete_by_key_documents_stack
                self._delete_by_key_documents_stack = []
                await self._mongo_coll.delete_many({"key": {"$in": buffer}})
            elif command == "delete_by_val" and self._delete_by_val_documents_stack:
                buffer = self._delete_by_val_documents_stack
                self._delete_by_val_documents_stack = []
                await self._mongo_coll.delete_many({"vals": {"$in": buffer}})

        async def insert_one(self, **kwargs):
            await self.execute_command(obj=kwargs["document"], command="insert")

        async def delete_many_by_key(self, **kwargs):
            await self.execute_command(key=kwargs["key"], command="delete_by_key")

        async def delete_many_by_val(self, **kwargs):
            await self.execute_command(val=kwargs["val"], command="delete_by_val")

    def _copy_settings(settings):
        """Copy nested dicts. Other values, such as event listeners, are shared because some cannot be copied."""
        return {key: _copy_settings(value) if isinstance(value, dict) else value for key, value in settings.items()}

    class AsyncMongoStorage:
        """Base class for asynchronous MongoDB-based storage containers.

        :param dict config: MongoDB storage units require a configuration
            of the form::

                storage_config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}

            one can refer to system environment variables via::

                storage_config={
                    'type': 'aiomongo',
                    'mongo': {
                        'host': {'env': 'MONGO_HOSTNAME',
                                 'default':'localhost'},
                        'port': 27017}
                    }
                }

        :param bytes or str name: see :class:`datasketch.storage.RedisStorage` (default = None).
        """

        DEFAULT_BATCH_SIZE = 1000

        def __init__(self, config, name=None):
            if config["type"] != "aiomongo":
                raise ValueError("Storage type <{}> not supported".format(config["type"]))
            # Pickling and status() read these settings, so later caller mutations must not reach them.
            self._config = _copy_settings(config)
            self._mongo_param = self._parse_config(self._config["mongo"])

            if not name:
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

            self._batch_size = self.DEFAULT_BATCH_SIZE
            self._mongo_client = pymongo.AsyncMongoClient(dsn, **additional_args)
            self._collection = self._mongo_client.get_default_database(db_lsh).get_collection(self._collection_name)

            self._initialized = True
            self._buffer = AsyncMongoBuffer(self._collection, self._batch_size)

        async def close(self):
            fs = (self._buffer.execute(command) for command in ("insert", "delete_by_key", "delete_by_val"))
            try:
                results = await asyncio.gather(*fs, return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
            finally:
                await self._mongo_client.close()

        @property
        def batch_size(self):
            return self._batch_size

        @batch_size.setter
        def batch_size(self, value):
            self._batch_size = value
            self._buffer.batch_size = value

        @property
        def initialized(self):
            return self._initialized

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
            state["_initialized"] = False
            return state

        def __setstate__(self, state):
            self.__dict__ = state
            batch_size = state.get("_batch_size", self.DEFAULT_BATCH_SIZE)
            self.__init__(self._config, name=self._name)
            self.batch_size = batch_size

    class AsyncMongoListStorage(OrderedStorage, AsyncMongoStorage):
        async def _clear(self):
            if "collection_name" in self.mongo_param:
                raise ValueError("Cannot isolate an index with a fixed collection_name")
            await self._collection.delete_many({})

        async def keys(self):
            return [doc["key"] async for doc in self._collection.find(projection={"_id": False, "vals": False})]

        async def get(self, key: str):
            return list(
                chain.from_iterable(
                    [
                        doc["vals"]
                        async for doc in self._collection.find(
                            filter={"key": key}, projection={"_id": False, "key": False}
                        )
                    ]
                )
            )

        async def insert(self, key, *vals, **kwargs):
            buffer = kwargs.pop("buffer", False)
            if buffer:
                await self._insert(self._buffer, key, *vals)
            else:
                await self._insert(self._collection, key, *vals)

        async def _insert(self, obj, key, *values):
            await obj.insert_one(document={"key": key, "vals": values})

        async def remove(self, *keys, **kwargs):
            buffer = kwargs.pop("buffer", False)
            if buffer:
                fs = (self._buffer.delete_many_by_key(key=key) for key in keys)
                await asyncio.gather(*fs)
            else:
                await self._collection.delete_many({"key": {"$in": keys}})

        async def remove_val(self, key, val, **kwargs):
            pass

        async def size(self):
            return await self._collection.count_documents({})

        async def itemcounts(self):
            async with await self._collection.aggregate(
                [{"$group": {"_id": "$key", "count": {"$sum": 1}}}]
            ) as cursor:
                return {doc["_id"]: doc["count"] async for doc in cursor}

        async def has_key(self, key):
            return bool(await self._collection.find_one({"key": key}))

        async def getmany(self, *keys):
            return await asyncio.gather(*(self.get(key) for key in keys))

        async def status(self):
            status = self._parse_config(
                {key: value for key, value in self._config["mongo"].items() if key in _MONGO_STATUS_FIELDS}
            )
            status.update({"keyspace_size": await self.size()})
            return status

        async def empty_buffer(self):
            fs = (self._buffer.execute(command) for command in ("insert", "delete_by_key", "delete_by_val"))
            await asyncio.gather(*fs)

    class AsyncMongoSetStorage(UnorderedStorage, AsyncMongoListStorage):
        async def get(self, key):
            keys = [
                doc["vals"]
                async for doc in self._collection.find(filter={"key": key}, projection={"_id": False, "key": False})
            ]
            return frozenset(keys)

        async def _insert(self, obj, key, *values):
            await obj.insert_one(document={"key": key, "vals": values[0]})

        async def remove(self, *keys, **kwargs):
            pass

        async def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            if buffer:
                await self._buffer.delete_many_by_val(val=val)
            else:
                # A set member can span multiple documents after unchecked inserts.
                await self._collection.delete_many({"key": key, "vals": val})


# Redis-based async storage classes are only defined when both redis package
# and RedisStorage are available (optional dependencies)
if redis is not None and RedisStorage is not None:

    class AsyncRedisBuffer(redis.client.Pipeline):
        def __init__(self, connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
            self._buffer_size = buffer_size
            self._flush_lock = asyncio.Lock()
            super(AsyncRedisBuffer, self).__init__(
                connection_pool, response_callbacks, transaction, shard_hint=shard_hint
            )

        @property
        def buffer_size(self):
            return self._buffer_size

        @buffer_size.setter
        def buffer_size(self, value):
            self._buffer_size = value

        async def execute_command(self, *args, **kwargs):
            # execute() clears the command stack when it finishes, so commands
            # queued by concurrent inserts while it runs would be dropped.
            async with self._flush_lock:
                if len(self.command_stack) >= self._buffer_size:
                    await self.execute()
                res = super(AsyncRedisBuffer, self).execute_command(*args, **kwargs)
                if res is not self and (asyncio.iscoroutine(res) or asyncio.isfuture(res)):
                    await res

    class AsyncRedisStorage(RedisStorage):
        def __init__(self, config, name=None):
            self.config = config
            self._buffer_size = _DEFAULT_BUFFER_SIZE
            redis_param = self._parse_config(self.config["redis"])
            self._redis = redis.Redis(**redis_param)
            redis_buffer_param = self._parse_config(self.config.get("redis_buffer", {}))
            self._buffer = AsyncRedisBuffer(
                self._redis.connection_pool,
                self._redis.response_callbacks,
                transaction=redis_buffer_param.get("transaction", True),
                buffer_size=self._buffer_size,
            )
            if name is None:
                name = _random_name(_RANDOM_NAME_LENGTH)
            self._name = name
            self._initialized = True

        async def close(self):
            from inspect import isawaitable

            buf_close = getattr(self._buffer, "aclose", None) or getattr(self._buffer, "reset", None)
            try:
                if callable(buf_close):
                    res = buf_close()
                    if isawaitable(res):
                        await res
            finally:
                await self._redis.aclose()

        @property
        def batch_size(self):
            return self._buffer_size

        @batch_size.setter
        def batch_size(self, value):
            # Sessions set batch_size, but the Redis pipeline flushes on buffer_size.
            self._buffer_size = value
            self._buffer.buffer_size = value

        @property
        def initialized(self):
            return self._initialized

    class AsyncRedisListStorage(AsyncRedisStorage, OrderedStorage):  # AsyncRedisStorage overrides defaults of Storage
        async def keys(self):
            return await self._redis.hkeys(self._name)  # type: ignore

        async def _clear(self):
            # Keep the directory until all child keys are gone so retries are safe.
            if self._redis.connection_pool.connection_kwargs.get("decode_responses"):
                raise ValueError("Clearing binary Redis keys requires decode_responses=False")
            cursor = 0
            while True:
                cursor, entries = await self._redis.hscan(self._name, cursor=cursor, count=self.buffer_size)
                if entries:
                    await self._redis.delete(*(self.redis_key(key) for key in entries))
                if cursor == 0:
                    break
            await self._redis.delete(self._name)

        async def redis_keys(self):
            return await self._redis.hvals(self._name)  # type: ignore

        async def status(self):
            status = self._parse_config(
                {key: value for key, value in self.config["redis"].items() if key in _REDIS_STATUS_FIELDS}
            )
            status.update({"keyspace_size": await self.size()})
            return status

        async def get(self, key):
            return await self._get_items(self._redis, self.redis_key(key))

        async def getmany(self, *keys):
            if not keys:
                return []
            chunk_size = max(1, self.buffer_size)
            pipe = self._redis.pipeline()
            queue = pipe.lrange
            if len(keys) <= chunk_size:
                for key in keys:
                    queue(self.redis_key(key), 0, -1)
                return await pipe.execute()
            results = []
            for start in range(0, len(keys), chunk_size):
                for key in keys[start : start + chunk_size]:
                    queue(self.redis_key(key), 0, -1)
                results.extend(await pipe.execute())
            return results

        @staticmethod
        async def _get_items(r, k):
            return await r.lrange(k, 0, -1)

        async def remove(self, *keys, **kwargs):
            if not keys:
                return
            buffer = kwargs.pop("buffer", False)
            if buffer:
                await self._remove(self._buffer, *keys)
            else:
                await self._remove(self._redis, *keys)

        async def _remove(self, r, *keys):
            if not keys:
                return
            chunk_size = max(1, self.buffer_size)
            pipe = self._redis.pipeline() if r is self._redis else None
            for start in range(0, len(keys), chunk_size):
                chunk = keys[start : start + chunk_size]
                redis_keys = [self.redis_key(key) for key in chunk]
                if pipe is not None:
                    pipe.hdel(self._name, *chunk)
                    pipe.delete(*redis_keys)
                    await pipe.execute()
                else:
                    await r.hdel(self._name, *chunk)
                    await r.delete(*redis_keys)

        async def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            redis_key = self.redis_key(key)
            if buffer:
                await self._buffer.eval(self._REMOVE_LIST_VALUE, 2, redis_key, self._name, val, key)
            else:
                pipe = self._redis.pipeline()
                pipe.lrem(redis_key, 1, val)
                pipe.exists(redis_key)
                _, exists = await pipe.execute()
                if not exists:  # type: ignore
                    await self._redis.hdel(self._name, key)  # type: ignore

        async def insert(self, key, *vals, **kwargs):
            # Using buffer=True outside of an `insertion_session`
            # could lead to inconsistencies, because those
            # insertion will not be processed until the
            # buffer is cleared
            buffer = kwargs.pop("buffer", False)
            if buffer:
                await self._insert(self._buffer, key, *vals)
            else:
                await self._insert(self._redis, key, *vals)

        async def _insert(self, r, key, *values):
            if not values:
                return
            redis_key = self.redis_key(key)
            chunk_size = max(1, self.buffer_size)
            if r is self._redis:
                first = values[:chunk_size]
                pipe = self._redis.pipeline()
                pipe.hset(self._name, key, redis_key)
                pipe.rpush(redis_key, *first)
                await pipe.execute()
                for start in range(chunk_size, len(values), chunk_size):
                    await self._redis.rpush(redis_key, *values[start : start + chunk_size])
            else:
                await r.hset(self._name, key, redis_key)
                for start in range(0, len(values), chunk_size):
                    await r.rpush(redis_key, *values[start : start + chunk_size])

        async def size(self):
            return await self._redis.hlen(self._name)  # type: ignore

        async def itemcounts(self):
            ks = await self.keys()
            if not ks:
                return {}
            counts = {}
            chunk_size = max(1, self.buffer_size)
            pipe = self._redis.pipeline()
            for start in range(0, len(ks), chunk_size):
                pipe.multi()
                for k in ks[start : start + chunk_size]:
                    await self._get_len(pipe, self.redis_key(k))
                counts.update(zip(ks[start : start + chunk_size], await pipe.execute()))
            return counts

        @staticmethod
        async def _get_len(r, k):
            return await r.llen(k)

        async def has_key(self, key):
            return await self._redis.hexists(self._name, key)  # type: ignore

        async def empty_buffer(self):
            await self._buffer.execute()
            # To avoid broken pipes, recreate the connection
            # objects upon emptying the buffer
            await self._redis.aclose()
            buffer_size = self._buffer_size
            self.__init__(self.config, name=self._name)
            # __init__ resets the buffer size, so keep the session's batch size.
            self.batch_size = buffer_size

    class AsyncRedisSetStorage(UnorderedStorage, AsyncRedisListStorage):
        @staticmethod
        async def _get_items(r, k):
            return await r.smembers(k)

        async def getmany(self, *keys):
            if not keys:
                return []
            chunk_size = max(1, self.buffer_size)
            pipe = self._redis.pipeline()
            queue = pipe.smembers
            if len(keys) <= chunk_size:
                for key in keys:
                    queue(self.redis_key(key))
                return await pipe.execute()
            results = []
            for start in range(0, len(keys), chunk_size):
                for key in keys[start : start + chunk_size]:
                    queue(self.redis_key(key))
                results.extend(await pipe.execute())
            return results

        async def remove_val(self, key, val, **kwargs):
            buffer = kwargs.pop("buffer", False)
            redis_key = self.redis_key(key)
            if buffer:
                await self._buffer.eval(self._REMOVE_SET_VALUE, 2, redis_key, self._name, val, key)
            else:
                pipe = self._redis.pipeline()
                pipe.srem(redis_key, val)
                pipe.exists(redis_key)
                _, exists = await pipe.execute()
                if not exists:  # type: ignore
                    await self._redis.hdel(self._name, key)  # type: ignore

        async def _insert(self, r, key, *values):
            if not values:
                return
            redis_key = self.redis_key(key)
            chunk_size = max(1, self.buffer_size)
            if r is self._redis:
                first = values[:chunk_size]
                pipe = self._redis.pipeline()
                pipe.hset(self._name, key, redis_key)
                pipe.sadd(redis_key, *first)
                await pipe.execute()
                for start in range(chunk_size, len(values), chunk_size):
                    await self._redis.sadd(redis_key, *values[start : start + chunk_size])
            else:
                await r.hset(self._name, key, redis_key)
                for start in range(0, len(values), chunk_size):
                    await r.sadd(redis_key, *values[start : start + chunk_size])

        @staticmethod
        async def _get_len(r, k):
            return await r.scard(k)
