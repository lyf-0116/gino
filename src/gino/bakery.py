import copy
import inspect
import re

from sqlalchemy import text

from .api import GinoExecutor, _PlaceHolder
from .exceptions import UninitializedError, InitializedError


_PG_TYPE_ALIASES = {
    "smallint": "int2",
    "int2": "int2",
    "serial2": "int2",
    "smallserial": "int2",
    "integer": "int4",
    "int": "int4",
    "int4": "int4",
    "serial": "int4",
    "serial4": "int4",
    "bigint": "int8",
    "int8": "int8",
    "bigserial": "int8",
    "serial8": "int8",
    "real": "float4",
    "float4": "float4",
    "double precision": "float8",
    "float8": "float8",
    "numeric": "numeric",
    "decimal": "numeric",
    "boolean": "bool",
    "bool": "bool",
    "character varying": "varchar",
    "varchar": "varchar",
    "character": "bpchar",
    "char": "bpchar",
    "bpchar": "bpchar",
    "text": "text",
    "bytea": "bytea",
    "date": "date",
    "time": "time",
    "time without time zone": "time",
    "timetz": "timetz",
    "time with time zone": "timetz",
    "timestamp": "timestamp",
    "timestamp without time zone": "timestamp",
    "timestamptz": "timestamptz",
    "timestamp with time zone": "timestamptz",
    "json": "json",
    "jsonb": "jsonb",
    "uuid": "uuid",
    "inet": "inet",
    "cidr": "cidr",
    "macaddr": "macaddr",
    "bit": "bit",
    "varbit": "varbit",
}

_SA_TYPE_ALIASES = {
    "smallinteger": "int2",
    "integer": "int4",
    "biginteger": "int8",
    "string": "varchar",
    "unicode": "varchar",
    "unicodetext": "text",
    "text": "text",
    "boolean": "bool",
    "float": "float8",
    "numeric": "numeric",
    "datetime": "timestamp",
    "date": "date",
    "time": "time",
    "largebinary": "bytea",
    "json": "json",
    "jsonb": "jsonb",
}

_READ_ONLY_SQL = re.compile(
    r"(?is)^\s*(?:(?:--[^\n]*\n)|(?:/\*.*?\*/)|\s)*([a-z]+)"
)


def _normalize_pg_type(name):
    if name is None:
        return None
    name = str(name).strip().lower()
    return _PG_TYPE_ALIASES.get(name, name)


def _sa_type_key(type_):
    visit_name = getattr(type_, "__visit_name__", None)
    if visit_name is None:
        return None
    visit_name = visit_name.replace("_", "").lower()
    if visit_name == "datetime" and getattr(type_, "timezone", False):
        return "timestamptz"
    if visit_name == "time" and getattr(type_, "timezone", False):
        return "timetz"
    return _SA_TYPE_ALIASES.get(visit_name)


def _compiled_result_fingerprint(compiled):
    if compiled is None:
        return None

    result_columns = getattr(compiled, "_result_columns", None)
    if not result_columns:
        return None

    rv = []
    for column in result_columns:
        if isinstance(column, tuple):
            name = column[1] if len(column) > 1 else column[0]
            objects = column[2] if len(column) > 2 else None
            type_ = column[3] if len(column) > 3 else None
        else:
            name = getattr(column, "name", None)
            objects = getattr(column, "objects", None)
            type_ = getattr(column, "type", None)
        if not objects or getattr(objects[0], "table", None) is None:
            return None
        rv.append((str(name), _sa_type_key(type_)))
    return tuple(rv)


def _result_fingerprint(attributes):
    if attributes is None:
        return None

    rv = []
    for attribute in attributes:
        if hasattr(attribute, "name") and hasattr(attribute, "type"):
            name = attribute.name
            type_ = attribute.type
        elif isinstance(attribute, tuple) and len(attribute) >= 2:
            name, type_ = attribute[0], attribute[1]
        else:
            name, type_ = attribute, None
        type_name = getattr(type_, "name", None)
        if type_name is None and isinstance(type_, tuple) and len(type_) >= 2:
            type_name = type_[1]
        rv.append((str(name), _normalize_pg_type(type_name)))
    return tuple(rv)


def _compiled_fingerprint_matches(compiled, attributes):
    if compiled is None or attributes is None:
        return True
    if len(compiled) != len(attributes):
        return False
    for (compiled_name, compiled_type), (name, type_) in zip(compiled, attributes):
        if compiled_name != name:
            return False
        if compiled_type is not None and type_ is not None:
            if compiled_type != type_:
                return False
    return True


def _sql_is_read_only(sql):
    if not sql:
        return False
    match = _READ_ONLY_SQL.match(sql)
    if match is None:
        return False
    keyword = match.group(1).upper()
    if keyword == "EXPLAIN":
        return "ANALYZE" not in sql[:256].upper()
    return keyword in {"SELECT", "SHOW", "VALUES", "TABLE"}


def _compiled_is_write(compiled, sql=None):
    if compiled is not None:
        for name in ("isinsert", "isupdate", "isdelete"):
            if getattr(compiled, name, False):
                return True
        if not getattr(compiled, "isplaintext", False):
            sql = sql or str(compiled)
    return not _sql_is_read_only(sql)


class BakedQuery(GinoExecutor):
    """Represents a pre-compiled and possibly prepared query for faster execution.

    :class:`BakedQuery` is created by :meth:`Bakery.bake`, and can be executed by
    :class:`~gino.engine.GinoEngine` or :class:`~gino.engine.GinoConnection`. If there
    is a proper bind in the baked query, contextual execution APIs inherited from
    :class:`~.api.GinoExecutor` can also be used.

    .. versionadded:: 1.1
    """

    def __init__(self, elem, metadata, hash_=None):
        super().__init__(self)
        self._elem = elem
        self._metadata = metadata
        if hash_ is None:
            self._hash = hash(elem)
        else:
            self._hash = hash_
        self._compiled_sql = None
        self._sql = None
        self._compiled_attributes = None
        self._compiled_attributes_match = None
        self._attributes = None
        try:
            sql = str(elem)
        except Exception:
            sql = None
        self._is_write = _compiled_is_write(None, sql)

    def _set_sql(self, sql):
        self._sql = sql
        self._is_write = _compiled_is_write(self._compiled_sql, sql)

    def _execute_on_connection(self, conn, multiparams, params):
        return conn._execute_baked_query(self, multiparams, params)

    def get(self, _):
        """Internal API to get the :attr:`compiled_sql`.

        :param _: Ignored.
        """
        return self.compiled_sql

    def __setitem__(self, key, value):
        self._compiled_sql = value
        self._compiled_attributes = _compiled_result_fingerprint(value)
        self._is_write = _compiled_is_write(value, self._sql)

    @property
    def compiled_sql(self):
        """Internal API to get the SQLAlchemy compiled sql context."""
        return self._compiled_sql

    @property
    def sql(self):
        """Internal API to get the compiled raw SQL."""
        return self._sql

    @property
    def compiled_attributes(self):
        """Internal API to get the compiled result attribute fingerprint."""
        return self._compiled_attributes

    @property
    def attributes(self):
        """Internal API to get the last observed result attribute fingerprint."""
        return self._attributes

    @property
    def is_read_only(self):
        """Whether the baked statement can be safely replayed after invalidation."""
        return self._is_write is False

    def _set_attributes(self, attributes):
        rv = _result_fingerprint(attributes)
        if self._attributes is None:
            if self._compiled_attributes is not None:
                self._compiled_attributes_match = _compiled_fingerprint_matches(
                    self._compiled_attributes, rv
                )
        elif rv != self._attributes:
            self._compiled_attributes_match = False
        self._attributes = rv
        return rv

    @property
    def query(self):
        """Internal API to get the query instance before compilation."""
        return self._elem

    @property
    def bind(self):
        """Internal API to provide a proper bind if found."""
        rv = self._elem.bind
        if rv is not None:
            return rv
        if self._metadata is None:
            return _PlaceHolder(UninitializedError("Gino engine is not initialized."))
        return self._metadata.bind

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return self._hash == getattr(other, "_hash", None)

    def execution_options(self, **kwargs):
        """
        Set execution options on a shadow query of this baked query.

        The execution options set in this method won't affect the execution options in
        the baked query.

        Read :meth:`~gino.engine.GinoConnection.execution_options` for more
        information.

        :param options: Multiple execution options.
        :return: A shadow of the baked query with new execution options but still
                 functions as a baked query.
        """
        rv = _ShadowBakedQuery(self)
        return rv.execution_options(**kwargs)


class _ShadowBakedQuery(BakedQuery):
    def __init__(self, bq):
        super().__init__(bq.query, bq._metadata, hash(bq))
        self._compiled_sql = copy.copy(bq.compiled_sql)
        self._sql = bq._sql
        self._compiled_attributes = bq._compiled_attributes
        self._compiled_attributes_match = bq._compiled_attributes_match
        self._attributes = bq._attributes
        self._is_write = bq._is_write

    def execution_options(self, **kwargs):
        self._elem = self._elem.execution_options(**kwargs)
        self._compiled_sql.execution_options = self._elem.get_execution_options()
        return self


class Bakery:
    """Factory and warehouse of baked queries.

    You may provide a bakery to a :class:`~gino.engine.GinoEngine` during creation as
    the ``bakery`` keyword argument, and the engine will bake the queries and create
    corresponding prepared statements for each of the connections in the pool.

    A :class:`~gino.api.Gino` instance has a built-in :attr:`~gino.api.Gino.bakery`,
    it's automatically given to the engine during :meth:`~gino.api.Gino.set_bind` or
    :meth:`~gino.api.Gino.with_bind`.

    .. versionadded:: 1.1
    """

    query_cls = BakedQuery

    def __init__(self):
        self._queries = []
        self._closed = False

    def __iter__(self):
        return iter(self._queries)

    def bake(self, func_or_elem=None, **execution_options):
        """Bake a query.

        You can bake raw SQL strings or SQLAlchemy Core query instances. This method
        adds the given query into a queue in the bakery, and bakes it only when the
        bakery is set to an :class:`~gino.engine.GinoEngine` from which the bakery could
        learn about the SQL dialect and compile the queries into SQL. Once done, the
        bakery is "closed", you can neither give it to another engine, nor use it to
        bake more queries.

        :param func_or_elem: A :class:`str` or a SQLAlchemy Core query instance, or a
                             function that returns such results.
        :param execution_options: Shortcut to add SQLAlchemy execution options to the
                                  query.
        :return: A :class:`BakedQuery` instance.
        """
        if self._closed:
            raise InitializedError(
                "The bakery is closed. Please bake before feeding this bakery to a "
                "engine constructor."
            )

        if func_or_elem is None:

            def _wrapper(val):
                return self.bake(val, **execution_options)

            return _wrapper

        if callable(func_or_elem):
            if inspect.signature(func_or_elem).parameters:
                # bake decorator on model level, make it a declared_attr

                def _wrapper(cls):
                    return self.bake(func_or_elem(cls), **execution_options)

                _wrapper.__declared_attr_with_table__ = True

                return _wrapper
            else:
                elem = func_or_elem()
        else:
            elem = func_or_elem

        metadata = execution_options.pop("metadata", None)
        if isinstance(elem, str):
            elem = text(elem)
        if execution_options:
            elem = elem.execution_options(**execution_options)
        bq = self.query_cls(elem, metadata)
        self._queries.append(bq)
        return bq
