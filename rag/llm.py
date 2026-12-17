"""Groq chat-completion client with retries and an on-disk cache.

Model: openai/gpt-oss-20b on Groq, temperature 0 so reruns are stable. RAGNova used
llama-3.1-8b-instant, but Groq shut that model down for free accounts on 16 Aug 2026
and names gpt-oss-20b as its replacement. Override with the GROQ_MODEL environment variable.

gpt-oss is a reasoning model: it thinks before answering, and those thinking tokens
count against the token limit. So we ask for low reasoning effort, hide the reasoning
text, and add REASONING_BUDGET tokens on top of each caller's max_tokens.
The key is read from the GROQ_API_KEY environment variable or a .env file.

Every prompt/response pair is cached in results/llm_cache.jsonl, keyed by a hash
of (model, prompt, max_tokens). Re-running a script costs no API calls, and a
crash halfway through loses nothing. Delete the file to force fresh calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "results" / "llm_cache.jsonl"
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
REASONING_BUDGET = 1024
URL = "https://api.groq.com/openai/v1/chat/completions"


def _load_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("GROQ_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("GROQ_API_KEY not set. Put GROQ_API_KEY=... in a .env file (see .env.example).")
    return key


class GroqLLM:
    def __init__(self, model: str = MODEL) -> None:
        import requests

        self._requests = requests
        self.model = model
        self.key = _load_key()
        self.cache: dict[str, str] = {}
        CACHE_PATH.parent.mkdir(exist_ok=True)
        if CACHE_PATH.exists():
            for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["response"]

    def _key(self, prompt: str, max_tokens: int) -> str:
        return hashlib.sha256(f"{self.model}\n{max_tokens}\n{prompt}".encode()).hexdigest()

    def complete(self, prompt: str, max_tokens: int = 300) -> str:
        key = self._key(prompt, max_tokens)
        if key in self.cache:
            return self.cache[key]
        resp = None
        for attempt in range(20):
            resp = self._requests.post(
                URL,
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model, "temperature": 0,
                      "max_completion_tokens": max_tokens + REASONING_BUDGET,
                      "reasoning_effort": "low", "include_reasoning": False,
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=60,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                # Free-tier rate limit: wait as long as Groq asks, else back off.
                wait = float(resp.headers.get("retry-after", 2 ** attempt))
                if wait > 900:
                    raise SystemExit(f"Groq daily limit reached; retry in about {wait/60:.0f} min. "
                                     f"Finished calls are cached, so just rerun later.\n{resp.text[:300]}")
                print(f"  rate limited, waiting {wait:.0f}s (attempt {attempt + 1}/20)", flush=True)
                time.sleep(wait + 1)
                continue
            if resp.status_code >= 400:
                raise SystemExit(f"Groq error {resp.status_code}: {resp.text[:500]}")
            break
        resp.raise_for_status()
        text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        if not text:
            raise SystemExit("Groq returned an empty answer (reasoning used up the token budget). "
                             "Raise REASONING_BUDGET in rag/llm.py and rerun; finished calls are cached.")
        self.cache[key] = text
        with CACHE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "model": self.model, "response": text}) + "\n")
        return text
