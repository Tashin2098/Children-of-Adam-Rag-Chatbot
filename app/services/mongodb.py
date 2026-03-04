from pymongo import MongoClient
from pymongo.errors import PyMongoError
from datetime import datetime
from typing import List, Dict, Optional
import uuid
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class MongoDBService:
    def __init__(self):
        self.client = MongoClient(settings.mongodb_url, serverSelectionTimeoutMS=5000)
        self.db = self.client.get_default_database()
        self.users = self.db["users"]
        self.conversations = self.db["conversations"]
        self.messages = self.db["messages"]
        self._ensure_indexes()

    # ---------------------------------------------------
    # Indexes
    # ---------------------------------------------------
    def _ensure_indexes(self):
        try:
            self.users.create_index("user_id", unique=True)
            self.conversations.create_index([("user_id", 1), ("updated_at", -1)])
            self.conversations.create_index("conversation_id", unique=True)
            self.messages.create_index([("conversation_id", 1), ("created_at", 1)])
            logger.info("MongoDB indexes ensured")
        except PyMongoError as e:
            logger.error(f"Mongo index error: {e}")

    # ---------------------------------------------------
    # Users
    # ---------------------------------------------------
    def get_or_create_user(self, user_id: str):
        user = self.users.find_one({"user_id": user_id})
        if not user:
            user_doc = {
                "user_id": user_id,
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
            }
            self.users.insert_one(user_doc)
            return user_doc
        return user

    # ---------------------------------------------------
    # Conversations
    # ---------------------------------------------------
    def start_conversation(self, user_id: str) -> str:
        conv_id = str(uuid.uuid4())
        conv_doc = {
            "conversation_id": conv_id,
            "user_id": user_id,
            "title": "New Chat",
            "title_generated": False,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow(),
        }
        self.conversations.insert_one(conv_doc)
        return conv_id

    def get_conversations(self, user_id: str, limit: int = 50) -> List[Dict]:
        cursor = (
            self.conversations.find({"user_id": user_id})
            .sort("updated_at", -1)
            .limit(limit)
        )
        return [
            {
                "conversation_id": c["conversation_id"],
                "title": c.get("title", "New Chat"),
                "created_at": c["created_at"].isoformat(),
                "updated_at": c["updated_at"].isoformat(),
            }
            for c in cursor
        ]

    # ---------------------------------------------------
    # Messages
    # ---------------------------------------------------
    def get_messages(self, conversation_id: str, limit: int = 200) -> List[Dict]:
        cursor = (
            self.messages.find({"conversation_id": conversation_id})
            .sort("created_at", 1)
            .limit(limit)
        )
        return [
            {
                "role": m["role"],
                "content": m["content"],
                "created_at": m["created_at"].isoformat(),
            }
            for m in cursor
        ]

    def add_message(self, conversation_id: str, role: str, content: str):
        clean = (content or "").strip()
        if not clean:
            return

        msg_doc = {
            "conversation_id": conversation_id,
            "role": role,
            "content": clean,
            "created_at": datetime.utcnow(),
        }

        result = self.messages.insert_one(msg_doc)
        logger.info(
            f"add_message: conv={conversation_id} role={role} chars={len(clean)} inserted_id={result.inserted_id}"
        )

        # Always bump conversation updated time
        self.conversations.update_one(
            {"conversation_id": conversation_id},
            {"$set": {"updated_at": datetime.utcnow()}},
        )

    # ---------------------------------------------------
    # Title Generation Logic
    # ---------------------------------------------------
    def should_generate_title(
        self, conversation_id: str, force: bool = False
    ) -> Optional[str]:
        """
        Returns excerpt if title should be generated.
        If force=True, ignores title_generated flag + allows regeneration even if title exists.
        """

        conv = self.conversations.find_one({"conversation_id": conversation_id})
        if not conv:
            return None

        # If not forcing and title is already meaningful, skip (keeps old behavior if you ever use force=False)
        if not force:
            if conv.get("title") and conv.get("title") != "New Chat":
                return None

        cursor = (
            self.messages.find({"conversation_id": conversation_id})
            .sort("created_at", 1)
            .limit(8)
        )
        msgs = list(cursor)

        if not msgs:
            return None

        # Need at least one user msg
        first_user = next(
            (m.get("content", "").strip() for m in msgs if m.get("role") == "user"),
            "",
        )
        if not first_user:
            return None

        parts = []
        for m in msgs:
            role = (m.get("role") or "").upper()
            content = (m.get("content") or "").strip()
            if content:
                parts.append(f"{role}: {content[:250]}")

        excerpt = "\n".join(parts).strip()
        if not excerpt or len(excerpt) < 10:
            return None

        return excerpt

    def update_conversation_title(self, conversation_id: str, title: str):
        """
        ✅ Updated: Allow updating title ALWAYS (needed for "generate title for every message").
        """
        title = (title or "").strip()
        if not title:
            return

        if len(title) > 60:
            title = title[:60]

        self.conversations.update_one(
            {"conversation_id": conversation_id},
            {
                "$set": {
                    "title": title,
                    "title_generated": True,
                    "title_updated_at": datetime.utcnow(),
                    "updated_at": datetime.utcnow(),
                }
            },
        )


mongo_service = MongoDBService()