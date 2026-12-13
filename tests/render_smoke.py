"""Run from the repository root with MINILM_DIR pointing to downloaded artifacts."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert os.environ["MINILM_DIR"]
from backend.main import app, health_check
from rag_engine import retriever
from rag_engine.embedder import embed_batch
import numpy as np

print("startup", health_check())
from rag_engine.agent_graph import agent_app
queries = ["What courses are offered?", "Where is the college located?"]
vectors = embed_batch(queries)
assert vectors.shape == (2, 384)
assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
assert retriever._index.d == 384
scores, ids = retriever._index.search(vectors, 3)
assert (ids >= 0).all()
print("after retrieval", health_check(), ids)
for i in range(40):
    retriever.retrieve(f"college admission details {i}")
assert not {"torch", "cv2", "transformers"} & sys.modules.keys()
print("after 40 searches", health_check())

from unittest.mock import patch
from fastapi.testclient import TestClient

with TestClient(app) as client:
    assert client.get("/health").json()["status"] == "healthy"
    assert client.post("/agent/ask", json={"question": ""}).status_code == 422
    with patch("rag_engine.agent_graph.ask_external", return_value="Test reply"), patch(
        "rag_engine.agent_graph.web_search", return_value={}
    ):
        result = client.post("/agent/ask", json={"question": queries[0]}).json()
        assert "Test reply" in result["answer"] and result["sources_count"] > 0
    files = {"file": ("test.png", b"test", "image/png")}
    assert client.post("/upload", files=files).status_code == 400
    with patch("multimodal.remote.process_input", return_value="test question"), patch(
        "backend.main.ask", return_value="Test answer"
    ):
        assert client.post("/upload?consent=true", files=files).json()["answer"] == "Test answer"
    print("API checks passed", health_check())
