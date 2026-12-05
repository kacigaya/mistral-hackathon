"""Shared ClickHouse client built from .env."""

import os

import clickhouse_connect
from dotenv import load_dotenv

load_dotenv()


def client():
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "default"),
        secure=True,
        connect_timeout=60,  # an idle Cloud service takes a few seconds to wake
    )
