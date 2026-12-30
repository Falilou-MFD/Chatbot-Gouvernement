"""Stockage en mémoire des historiques de conversation (multi-tour, TTL, capacité limitée)."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class _Conversation:
    history: deque[tuple[str, str]]
    updated_at: float = field(default_factory=time.monotonic)


class ConversationStore:
    def __init__(
        self,
        max_conversations: int = 500,
        ttl_seconds: int = 3600,
        max_turns: int = 6,
    ) -> None:
        self._max_conversations = max(1, max_conversations)
        self._ttl_seconds = ttl_seconds
        self._max_turns = max(1, max_turns)
        self._items: OrderedDict[str, _Conversation] = OrderedDict()
        self._lock = Lock()

    @staticmethod
    def new_id() -> str:
        return str(uuid.uuid4())

    def get_history(self, conversation_id: str | None) -> list[tuple[str, str]]:
        if not conversation_id:
            return []
        with self._lock:
            item = self._items.get(conversation_id)
            if item is None:
                return []
            if self._is_expired(item):
                self._items.pop(conversation_id, None)
                return []
            return list(item.history)

    def append(self, conversation_id: str, user_message: str, assistant_message: str) -> None:
        with self._lock:
            self._purge_expired()
            item = self._items.get(conversation_id)
            if item is None:
                item = _Conversation(deque(maxlen=self._max_turns * 2))
                self._items[conversation_id] = item
            item.history.append(("user", user_message))
            item.history.append(("assistant", assistant_message))
            item.updated_at = time.monotonic()
            self._items.move_to_end(conversation_id)
            while len(self._items) > self._max_conversations:
                self._items.popitem(last=False)

    def _is_expired(self, item: _Conversation) -> bool:
        return (time.monotonic() - item.updated_at) >= self._ttl_seconds

    def _purge_expired(self) -> None:
        expired = [key for key, item in self._items.items() if self._is_expired(item)]
        for key in expired:
            self._items.pop(key, None)
