import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_empty_body(client: AsyncClient):
    response = await client.post("/turns", json={})
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_missing_messages(client: AsyncClient):
    turn = {
        "session_id": "malformed-session",
        "user_id": "malformed-user",
        "timestamp": "2025-03-15T10:30:00Z"
    }
    response = await client.post("/turns", json=turn)
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_missing_session_id(client: AsyncClient):
    turn = {
        "user_id": "malformed-user",
        "messages": [],
        "timestamp": "2025-03-15T10:30:00Z"
    }
    response = await client.post("/turns", json=turn)
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_invalid_json(client: AsyncClient):
    response = await client.post("/turns", content="invalid json {", headers={"Content-Type": "application/json"})
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_unicode_content(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "malformed-session-unicode"
    sample_turn["user_id"] = "malformed-user-unicode"
    sample_turn["messages"][0]["content"] = "Hello 👋 🌍! Testing some unicode: 漢字 and ñ."
    response = await client.post("/turns", json=sample_turn)
    assert response.status_code == 201
    
    await client.delete("/users/malformed-user-unicode")

@pytest.mark.asyncio
async def test_very_long_content(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "malformed-session-long"
    sample_turn["user_id"] = "malformed-user-long"
    sample_turn["messages"][0]["content"] = "A" * 20000  # 20k characters
    response = await client.post("/turns", json=sample_turn)
    assert response.status_code == 201
    
    await client.delete("/users/malformed-user-long")

@pytest.mark.asyncio
async def test_empty_messages(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "malformed-session-empty-msg"
    sample_turn["user_id"] = "malformed-user-empty-msg"
    sample_turn["messages"] = []
    response = await client.post("/turns", json=sample_turn)
    assert response.status_code == 201
    
    await client.delete("/users/malformed-user-empty-msg")

@pytest.mark.asyncio
async def test_recall_missing_query(client: AsyncClient):
    req = {
        "session_id": "req-session",
        "user_id": "req-user"
    }
    response = await client.post("/recall", json=req)
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_search_missing_query(client: AsyncClient):
    req = {
        "session_id": "req-session",
        "user_id": "req-user"
    }
    response = await client.post("/search", json=req)
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_delete_nonexistent_session(client: AsyncClient):
    response = await client.delete("/sessions/does-not-exist-12345")
    assert response.status_code == 204

@pytest.mark.asyncio
async def test_delete_nonexistent_user(client: AsyncClient):
    response = await client.delete("/users/does-not-exist-12345")
    assert response.status_code == 204
