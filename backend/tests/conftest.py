import pytest_asyncio

from app.db.session import async_engine


@pytest_asyncio.fixture(autouse=True)
async def _dispose_async_engine():
    yield
    await async_engine.dispose()


@pytest_asyncio.fixture(scope="session", loop_scope="session", autouse=True)
async def _setup_agent_checkpointer():
    from app.services.agent_graph import ensure_checkpointer_setup

    await ensure_checkpointer_setup()
