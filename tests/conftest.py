import pytest
import pytest_asyncio
import httpx
from src.main import app

@pytest_asyncio.fixture
async def client():
    async with httpx.AsyncClient(app=app, base_url="http://test") as ac:
        yield ac

@pytest.fixture
def sample_turn():
    return {
        "session_id": "test-session-1",
        "user_id": "test-user-1",
        "messages": [
            {"role": "user", "content": "I just moved to Berlin from NYC last month. Loving it so far."},
            {"role": "assistant", "content": "That sounds exciting! Berlin is a great city. How are you settling in?"}
        ],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {}
    }
