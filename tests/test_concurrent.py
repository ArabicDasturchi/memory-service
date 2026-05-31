import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_two_users_no_bleed(client: AsyncClient):
    # User A
    turn_a = {
        "session_id": "session-a",
        "user_id": "user-a",
        "messages": [
            {"role": "user", "content": "I live in Tokyo."}
        ],
        "timestamp": "2025-03-15T10:00:00Z"
    }
    
    # User B
    turn_b = {
        "session_id": "session-b",
        "user_id": "user-b",
        "messages": [
            {"role": "user", "content": "I live in Paris."}
        ],
        "timestamp": "2025-03-15T10:05:00Z"
    }
    
    await client.post("/turns", json=turn_a)
    await client.post("/turns", json=turn_b)
    
    # Recall for User A
    recall_req_a = {
        "query": "Where do I live?",
        "session_id": "session-a-2",
        "user_id": "user-a",
        "max_tokens": 1024
    }
    res_a = await client.post("/recall", json=recall_req_a)
    assert res_a.status_code == 200
    ctx_a = res_a.json()["context"]
    assert "Tokyo" in ctx_a
    assert "Paris" not in ctx_a
    
    # Recall for User B
    recall_req_b = {
        "query": "Where do I live?",
        "session_id": "session-b-2",
        "user_id": "user-b",
        "max_tokens": 1024
    }
    res_b = await client.post("/recall", json=recall_req_b)
    assert res_b.status_code == 200
    ctx_b = res_b.json()["context"]
    assert "Paris" in ctx_b
    assert "Tokyo" not in ctx_b
    
    # Cleanup
    await client.delete("/users/user-a")
    await client.delete("/users/user-b")

@pytest.mark.asyncio
async def test_same_user_cross_session(client: AsyncClient):
    # Session 1
    turn_1 = {
        "session_id": "session-1",
        "user_id": "user-shared",
        "messages": [
            {"role": "user", "content": "My favorite color is blue."}
        ],
        "timestamp": "2025-03-15T10:00:00Z"
    }
    
    # Session 2
    turn_2 = {
        "session_id": "session-2",
        "user_id": "user-shared",
        "messages": [
            {"role": "user", "content": "I really like pizza."}
        ],
        "timestamp": "2025-03-15T10:05:00Z"
    }
    
    await client.post("/turns", json=turn_1)
    await client.post("/turns", json=turn_2)
    
    # Recall in Session 3
    recall_req = {
        "query": "What are my favorite things?",
        "session_id": "session-3",
        "user_id": "user-shared",
        "max_tokens": 1024
    }
    res = await client.post("/recall", json=recall_req)
    assert res.status_code == 200
    ctx = res.json()["context"]
    
    # Should contain info from both previous sessions
    assert "blue" in ctx.lower()
    assert "pizza" in ctx.lower()
    
    # Cleanup
    await client.delete("/users/user-shared")
