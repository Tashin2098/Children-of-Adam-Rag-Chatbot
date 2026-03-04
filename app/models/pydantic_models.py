from pydantic import BaseModel, Field
from typing import Optional, List, Dict


class StartConversationRequest(BaseModel):
    user_id: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    citations: List[Dict]
    tokens_used: int


class ConversationList(BaseModel):
    conversations: List[Dict]


class MessageList(BaseModel):
    messages: List[Dict]