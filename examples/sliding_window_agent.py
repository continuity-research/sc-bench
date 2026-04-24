"""
Reference implementation: sliding window agent.
Keeps the last N turns in context. No compilation, no persistent memory.
Establishes the sliding-window baseline reported in the CCR paper.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import AgentInterface

# Replace with your LLM client
try:
    import anthropic
    CLIENT = anthropic.Anthropic()
    MODEL  = "claude-3-5-haiku-20241022"
except ImportError:
    CLIENT = None
    MODEL  = None


class Agent(AgentInterface):
    WINDOW_TOKENS = 8192

    def __init__(self):
        self.history: list[dict] = []

    def start_session(self, session_id: str, prior_sessions: list[dict]) -> None:
        # Sliding window: take last N turns from prior sessions, truncated to token budget
        self.history = []
        for session in prior_sessions:
            for turn in session.get("turns", []):
                self.history.append({"role": turn["role"], "content": turn["content"]})

        # Truncate to approximate token window
        # Rough estimate: 1 token ≈ 4 chars
        total_chars = sum(len(t["content"]) for t in self.history)
        while total_chars > self.WINDOW_TOKENS * 4 and self.history:
            removed = self.history.pop(0)
            total_chars -= len(removed["content"])

    def respond(self, message: str) -> str:
        self.history.append({"role": "user", "content": message})

        if CLIENT is None:
            # Stub response for testing without API key
            return f"[Stub response to: {message[:80]}]"

        response = CLIENT.messages.create(
            model=MODEL,
            max_tokens=512,
            messages=self.history,
        )
        reply = response.content[0].text
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def end_session(self) -> dict:
        return {"turns": self.history}
