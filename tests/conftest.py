from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from evalwatch.api.app import create_app
from evalwatch.config import Settings
from evalwatch.db import init_db
from evalwatch.evaluators import DEFAULT_SUITE, build_suite
from evalwatch.schemas import Interaction


@pytest.fixture
def item() -> Interaction:
    return Interaction(
        app="test",
        version="v1",
        model="medium-chat",
        prompt="How long do refunds take?",
        response="Refunds are processed within 5 business days after we receive the item.",
        reference="Refunds are processed within 5 business days.",
        context=["Refunds are processed within 5 business days after we receive the returned item."],
        latency_ms=900,
        input_tokens=400,
        output_tokens=40,
    )


@pytest.fixture
def suite():
    return build_suite(DEFAULT_SUITE)


@pytest.fixture
def session():
    maker = init_db("sqlite://")
    with maker() as s:
        yield s


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(database_url=f"sqlite:///{tmp_path / 'api.db'}", api_key=None, suite_file=None)


@pytest.fixture
def client(settings) -> TestClient:
    return TestClient(create_app(settings))
