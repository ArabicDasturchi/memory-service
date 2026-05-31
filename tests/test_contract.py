import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_health(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

@pytest.mark.asyncio
async def test_create_turn(client: AsyncClient, sample_turn):
    response = await client.post("/turns", json=sample_turn)
    assert response.status_code == 201
    assert "id" in response.json()

@pytest.mark.asyncio
async def test_create_turn_and_recall(client: AsyncClient, sample_turn):
    # Setup unique session/user
    sample_turn["session_id"] = "contract-session-recall"
    sample_turn["user_id"] = "contract-user-recall"
    
    # 1. Create turn
    response = await client.post("/turns", json=sample_turn)
    assert response.status_code == 201
    
    # 2. Recall
    recall_req = {
        "query": "Where did the user move to?",
        "session_id": "contract-session-recall-2",
        "user_id": "contract-user-recall",
        "max_tokens": 1024
    }
    response2 = await client.post("/recall", json=recall_req)
    assert response2.status_code == 200
    data = response2.json()
    assert "context" in data
    assert "citations" in data
    
    # Cleanup
    await client.delete(f"/users/contract-user-recall")

@pytest.mark.asyncio
async def test_recall_empty_user(client: AsyncClient):
    recall_req = {
        "query": "Where did the user move to?",
        "session_id": "empty-user-session",
        "user_id": "nonexistent-user-123",
        "max_tokens": 1024
    }
    response = await client.post("/recall", json=recall_req)
    assert response.status_code == 200
    data = response.json()
    assert data["context"] == ""
    assert data["citations"] == []

@pytest.mark.asyncio
async def test_get_user_memories(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "contract-session-mems"
    sample_turn["user_id"] = "contract-user-mems"
    await client.post("/turns", json=sample_turn)
    
    response = await client.get("/users/contract-user-mems/memories")
    assert response.status_code == 200
    data = response.json()
    assert "memories" in data
    assert isinstance(data["memories"], list)
    
    # Cleanup
    await client.delete("/users/contract-user-mems")

@pytest.mark.asyncio
async def test_search(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "contract-session-search"
    sample_turn["user_id"] = "contract-user-search"
    await client.post("/turns", json=sample_turn)
    
    search_req = {
        "query": "Berlin",
        "session_id": "contract-session-search",
        "user_id": "contract-user-search",
        "limit": 10
    }
    response = await client.post("/search", json=search_req)
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert isinstance(data["results"], list)
    
    # Cleanup
    await client.delete("/users/contract-user-search")

@pytest.mark.asyncio
async def test_delete_session(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "contract-session-del"
    sample_turn["user_id"] = "contract-user-del"
    await client.post("/turns", json=sample_turn)
    
    response = await client.delete("/sessions/contract-session-del")
    assert response.status_code == 204
    
    # Clean user
    await client.delete("/users/contract-user-del")

@pytest.mark.asyncio
async def test_delete_user(client: AsyncClient, sample_turn):
    sample_turn["session_id"] = "contract-session-delu"
    sample_turn["user_id"] = "contract-user-delu"
    await client.post("/turns", json=sample_turn)
    
    response = await client.delete("/users/contract-user-delu")
    assert response.status_code == 204

@pytest.mark.asyncio
async def test_turn_with_tool_message(client: AsyncClient):
    turn = {
        "session_id": "tool-session",
        "user_id": "tool-user",
        "messages": [
            {"role": "user", "content": "What's the weather in London?"},
            {"role": "assistant", "content": "Let me check."},
            {"role": "tool", "name": "get_weather", "content": '{"temp": 15, "city": "London"}'}
        ],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {}
    }
    response = await client.post("/turns", json=turn)
    assert response.status_code == 201
    
    await client.delete("/users/tool-user")

@pytest.mark.asyncio
async def test_turn_with_null_user_id(client: AsyncClient, sample_turn):
    sample_turn["user_id"] = None
    sample_turn["session_id"] = "null-user-session"
    response = await client.post("/turns", json=sample_turn)
    assert response.status_code == 201
    
    await client.delete("/sessions/null-user-session")
