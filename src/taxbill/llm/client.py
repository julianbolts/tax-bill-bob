"""Local LLM access via Ollama."""

from typing import TypeVar
import json
from urllib import request

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM:
    def __init__(self, model: str, embedding_model: str, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embedding_model = embedding_model

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
        """Free-form text generation."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        return resp["message"]["content"]

    def structured(self, schema: type[T], prompt: str, system: str | None = None) -> T:
        """Generate output constrained to a Pydantic schema."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "format": schema.model_json_schema(),
                "stream": False,
                "options": {"temperature": 0},
            },
        )
        return schema.model_validate_json(resp["message"]["content"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings with the local embedding model.

        This is used by vector/hybrid strategies, not the graphRAG demo path.
        """
        resp = self._post("/api/embed", {"model": self.embedding_model, "input": texts})
        return resp["embeddings"]
