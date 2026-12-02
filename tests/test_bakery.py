import asyncpg
import pytest
import sqlalchemy

from gino import UninitializedError, create_engine, InitializedError
from gino.bakery import Bakery, BakedQuery
from .models import db, User, PG_URL

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    "query",
    [
        User.query.where(User.id == db.bindparam("uid")),
        sqlalchemy.text("SELECT * FROM gino_users WHERE id = :uid"),
        "SELECT * FROM gino_users WHERE id = :uid",
        lambda: User.query.where(User.id == db.bindparam("uid")),
        lambda: sqlalchemy.text("SELECT * FROM gino_users WHERE id = :uid"),
        lambda: "SELECT * FROM gino_users WHERE id = :uid",
    ],
)
@pytest.mark.parametrize("options", [dict(return_model=False), dict(loader=User)])
@pytest.mark.parametrize("api", [True, False])
@pytest.mark.parametrize("timeout", [None, 1])
async def test(query, options, sa_engine, api, timeout):
    uid = sa_engine.scalar(User.insert().returning(User.id))
    if timeout:
        options["timeout"] = timeout

    if api:
        b = db._bakery
        qs = [db.bake(query, **options)]
        if callable(query):
            qs.append(db.bake(**options)(query))
    else:
        b = Bakery()
        qs = [b.bake(query, **options)]
        if callable(query):
            qs.append(b.bake(**options)(query))

    for q in qs:
        assert isinstance(q, BakedQuery)
        assert q in list(b)
        assert q.sql is None
        assert q.compiled_sql is None
        assert q.compiled_attributes is None
        assert q.attributes is None

        with pytest.raises(UninitializedError):
            q.bind.first()
        with pytest.raises(UninitializedError):
            await q.first()

        for k, v in options.items():
            assert q.query.get_execution_options()[k] == v

    if api:
        e = await db.set_bind(PG_URL, min_size=1)
    else:
        e = await create_engine(PG_URL, bakery=b, min_size=1)

    with pytest.raises(InitializedError):
        b.bake("SELECT now()")

    with pytest.raises(InitializedError):
        await create_engine(PG_URL, bakery=b, min_size=0)

    try:
        for q in qs:
            assert q.sql is not None
            assert q.compiled_sql is not None
            if q.compiled_sql.isplaintext:
                assert q.compiled_attributes is None
            else:
                assert q.compiled_attributes is not None
            assert q.is_read_only

            if api:
                assert q.bind is e
            else:
                with pytest.raises(UninitializedError):
                    q.bind.first()
                with pytest.raises(UninitializedError):
                    await q.first()

            if api:
                rv = await q.first(uid=uid)
            else:
                rv = await e.first(q, uid=uid)

            if options.get("return_model", True):
                assert isinstance(rv, User)
                assert rv.id == uid
            else:
                assert rv[0] == rv[User.id] == rv["id"] == uid
            assert q.attributes is not None

            eq = q.execution_options(return_model=True, loader=User)
            assert eq is not q
            assert isinstance(eq, BakedQuery)
            assert type(eq) is not BakedQuery
            assert eq in list(b)
            assert eq.sql == q.sql
            assert eq.compiled_sql is not q.compiled_sql
            assert eq.attributes == q.attributes

            if api:
                assert q.bind is e
            else:
                with pytest.raises(UninitializedError):
                    eq.bind.first()
                with pytest.raises(UninitializedError):
                    await eq.first()

            assert eq.query.get_execution_options()["return_model"]
            assert eq.query.get_execution_options()["loader"] is User

            if api:
                rv = await eq.first(uid=uid)
                non = await eq.first(uid=uid + 1)
                rvl = await eq.all(uid=uid)
            else:
                rv = await e.first(eq, uid=uid)
                non = await e.first(eq, uid=uid + 1)
                rvl = await e.all(eq, uid=uid)

            assert isinstance(rv, User)
            assert rv.id == uid

            assert non is None

            assert len(rvl) == 1
            assert rvl[0].id == uid

            # original query is not affected
            if api:
                rv = await q.first(uid=uid)
            else:
                rv = await e.first(q, uid=uid)

            if options.get("return_model", True):
                assert isinstance(rv, User)
                assert rv.id == uid
            else:
                assert rv[0] == rv[User.id] == rv["id"] == uid

    finally:
        if api:
            await db.pop_bind().close()
        else:
            await e.close()


async def test_baked_query_read_recovers_from_schema_change():
    b = Bakery()
    q = b.bake("SELECT * FROM gino_bakery_read WHERE id = :id")
    e = await create_engine(PG_URL, bakery=b, min_size=1, max_size=1, prebake=False)

    try:
        async with e.acquire() as conn:
            await conn.status(
                "CREATE TEMP TABLE gino_bakery_read "
                "(id serial PRIMARY KEY, val integer)"
            )
            await conn.status("INSERT INTO gino_bakery_read (val) VALUES (1)")
            assert await conn.first(q, id=1) == (1, 1)

            generation = e._pool._generation
            await conn.status(
                "ALTER TABLE gino_bakery_read ADD COLUMN extra text"
            )
            assert await conn.first(q, id=1) == (1, 1, None)
            assert e._pool._generation > generation
            assert await conn.first(q, id=1) == (1, 1, None)

            await conn.status(
                "ALTER TABLE gino_bakery_read ALTER COLUMN val TYPE bigint"
            )

            assert await conn.first(q, id=1) == (1, 1, None)
            assert q.attributes == (
                ("id", "int4"),
                ("val", "int8"),
                ("extra", "text"),
            )
    finally:
        await e.close()


async def test_baked_query_write_is_not_replayed():
    b = Bakery()
    q = b.bake(
        "INSERT INTO gino_bakery_write (val) VALUES (:val) RETURNING id, val"
    )
    e = await create_engine(PG_URL, bakery=b, min_size=1, max_size=1, prebake=False)

    try:
        async with e.acquire() as conn:
            await conn.status(
                "CREATE TEMP TABLE gino_bakery_write "
                "(id serial PRIMARY KEY, val integer)"
            )
            await conn.first(q, val=1)

            await conn.status(
                "ALTER TABLE gino_bakery_write ALTER COLUMN val TYPE bigint"
            )

            with pytest.raises(asyncpg.InvalidCachedStatementError):
                await conn.first(q, val=2)
            assert await conn.scalar("SELECT count(*) FROM gino_bakery_write") == 1

            assert await conn.first(q, val=2) == (2, 2)
            assert await conn.scalar("SELECT count(*) FROM gino_bakery_write") == 2
    finally:
        await e.close()


async def test_baked_query_rebuilds_on_pool_generation():
    b = Bakery()
    q = b.bake("SELECT 1")
    e = await create_engine(PG_URL, bakery=b, min_size=1, max_size=1)

    try:
        async with e.acquire() as conn:
            before = conn.raw_connection.baked_queries[q]
            e._pool.invalidate_baked_queries()
            assert await conn.scalar(q) == 1
            after = conn.raw_connection.baked_queries[q]
            assert after is not before
    finally:
        await e.close()


async def test_init_hooks():
    b = Bakery()
    q = b.bake("SELECT 123")
    hooked_conn = None

    async def init(con):
        nonlocal hooked_conn
        hooked_conn = con

    e = await create_engine(
        PG_URL, bakery=b, isolation_level="READ_UNCOMMITTED", init=init, min_size=0
    )
    async with e.acquire() as conn:
        assert (
            await e.dialect.get_isolation_level(conn.raw_connection)
            == "READ UNCOMMITTED"
        )
        assert await conn.scalar(q) == 123
        assert hooked_conn is conn.raw_connection._con


async def test_class_level_bake():
    class BakeOnClass(db.Model):
        __tablename__ = "bake_on_class_test"

        name = db.Column(db.String, primary_key=True)

        @db.bake
        def getter(cls):
            return cls.query.where(cls.name == db.bindparam("name"))

    async with db.with_bind(PG_URL, prebake=False):
        await db.gino.create_all()
        try:
            await BakeOnClass.create(name="exist")
            assert (await BakeOnClass.getter.one(name="exist")).name == "exist"
            assert (await BakeOnClass.getter.one_or_none(name="nonexist")) is None
        finally:
            await db.gino.drop_all()
