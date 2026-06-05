"""Local LLM access via Ollama.

This is the only place in the codebase that talks to the model server. Keeping
it behind one small class means the rest of the app depends on three verbs —
`chat`, `structured`, `embed` — and never on Ollama specifics.

We use the official `ollama` Python package rather than raw HTTP because it
accepts a JSON schema directly in the `format` argument, which is the cleanest
way to get reliable structured output from Gemma 4. Confirm the installed
package version exposes the attribute access used below (`.message.content`,
`.embeddings`); older versions returned plain dicts, in which case switch to
`resp["message"]["content"]`.
"""

from typing import TypeVar
import ollama
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM:
    def __init__(self, model: str, embedding_model: str, host: str | None = None):
        # `host` is optional; Ollama defaults to http://localhost:11434.
        self._client = ollama.Client(host=host) if host else ollama.Client()
        self.model = model
        self.embedding_model = embedding_model

    def chat(self, prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
        """Free-form text generation. Low temperature by default because this is
        an analysis tool, not a creative one."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": temperature},
        )
        return resp.message.content

    def structured(self, schema: type[T], prompt: str, system: str | None = None) -> T:
        """Generate output constrained to a Pydantic schema.

        We pass the model's JSON schema as `format`, so Gemma is forced to emit
        valid JSON in that shape. Temperature is pinned to 0 for determinism —
        extraction should be reproducible. We validate the result through
        Pydantic so malformed output raises here rather than corrupting a later
        stage (the pipeline guardrail: reject, don't propagate)."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat(
            model=self.model,
            messages=messages,
            format=schema.model_json_schema(),
            options={"temperature": 0},
        )
        return schema.model_validate_json(resp.message.content)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings with the local embedding model."""
        resp = self._client.embed(model=self.embedding_model, input=texts)
        return resp.embeddings
