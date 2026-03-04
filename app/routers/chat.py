from fastapi import APIRouter, HTTPException
from typing import Dict, Tuple
import logging
import time

from app.models.pydantic_models import (
    ChatRequest,
    ChatResponse,
    ConversationList,
    MessageList,
    StartConversationRequest,
)
from app.services.mongodb import mongo_service
from app.services.rag import rag_processor
from app.services.llm import generate_answer_async, generate_chat_title_async, truncate_to_tokens
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])

SUPPORT_FALLBACK = (
    "I don't have that specific information. Please contact support at 0300 321 0032 "
    "or info@childrenofadam.net."
)

ASSISTANT_ERROR_FALLBACK = "Sorry, I'm having trouble answering right now."


def is_greeting(text: str) -> bool:
    t = (text or "").strip().lower()
    t = "".join(ch for ch in t if ch.isalnum() or ch.isspace()).strip()

    greetings = {
        "hi",
        "hello",
        "hey",
        "assalamualaikum",
        "asalamualaikum",
        "assalamu alaikum",
        "assalamu alaikom",
        "salam",
        "aoa",
    }
    return t in greetings


def classify_intent(text: str) -> str:
    t = (text or "").lower().strip()

    if any(x in t for x in [
        "donate a lot", "big donation", "huge donation", "large donation",
        "i want to donate", "i want to give", "give more", "help a lot"
    ]):
        return "generosity"

    if any(x in t for x in ["refund", "return", "mistake", "wrong donation", "cancel", "chargeback"]):
        return "policy_refund"

    if any(x in t for x in ["how", "steps", "guide", "where do i", "how do i", "process", "can you explain"]):
        return "howto"

    if any(x in t for x in ["apple pay", "google pay", "paypal", "stripe", "credit card", "debit card", "currency", "maximum", "max"]):
        return "unknown_details"

    if any(x in t for x in ["minimum", "min", "amount", "split", "causes", "daily sadaqah", "what is", "purpose"]):
        return "faq"

    return "general"


def intent_plan(intent: str) -> Tuple[int, int, int]:
    # (recent_user_msgs, retrieve_k, top_chunks_used)
    if intent == "faq":
        return (2, 5, 1)
    if intent == "howto":
        return (3, 6, 2)
    if intent == "policy_refund":
        return (3, 6, 2)
    if intent == "generosity":
        return (2, 6, 2)
    if intent == "unknown_details":
        return (2, 5, 1)
    return (3, 6, 2)


def build_style_hint(intent: str) -> str:

    if intent == "generosity":
        return (
            "STYLE:\n"
            "- If (and only if) the user expresses generosity/gratitude, start with ONE short warm line "
            "(e.g., 'MashaAllah' / 'May Allah reward you').\n"
            "- Then answer practically.\n"
            "- Use the excerpts as your primary reference; paraphrase naturally.\n"
            "- 2–5 sentences max.\n"
            "- Do NOT invent app features/payment methods/currencies/receipts.\n"
        )

    if intent == "howto":
        return (
            "STYLE:\n"
            "- Give 3–6 short steps (numbered or bullets).\n"
            "- Keep it action-oriented for a logged-in app user.\n"
            "- Use excerpts as reference and paraphrase.\n"
            "- If a required detail is not clearly supported, say it isn’t confirmed and suggest contacting support.\n"
            "- Do NOT mention documents/excerpts/context.\n"
        )

    if intent == "policy_refund":
        return (
            "STYLE:\n"
            "- Be calm, clear, and supportive.\n"
            "- 3–6 sentences (or 3–5 bullets) max.\n"
            "- State only what is supported by excerpts; paraphrase.\n"
            "- If anything policy-critical is unclear/missing, say it isn’t confirmed and end with support contact.\n"
        )

    if intent == "unknown_details":
        return (
            "STYLE:\n"
            "- 1–3 sentences max.\n"
            "- If not clearly supported by excerpts, say: 'That detail isn’t confirmed in the available information.'\n"
            "- Then direct to support (phone/email).\n"
            "- Do NOT guess payment methods, currencies, receipts, limits, or app settings.\n"
        )

    if intent == "faq":
        return (
            "STYLE:\n"
            "- Answer directly in 1–3 sentences.\n"
            "- Paraphrase; no copy/paste.\n"
            "- If the user asks to summarize, keep it to 2–3 sentences.\n"
            "- No extra filler.\n"
        )

    return (
        "STYLE:\n"
        "- Answer concisely (2–6 sentences).\n"
        "- Use excerpts as primary reference; paraphrase naturally.\n"
        "- Light common-sense reasoning is allowed only to connect steps; do NOT invent product features.\n"
        "- If important info is missing/unclear, say it isn’t confirmed and suggest contacting support.\n"
        "- Do NOT mention documents/excerpts/context.\n"
    )


def normalize_query(user_text: str, intent: str) -> str:
    t = user_text or ""
    tl = t.lower()

    if intent in ("generosity", "faq", "howto"):
        if any(w in tl for w in ["donate", "donation", "sadaqah", "give", "charity", "daily sadaqah"]):
            return t + " daily sadaqah minimum amount manual donation split causes"

    if intent == "policy_refund":
        return t + " refund policy cancel donation mistake charge"

    if intent == "unknown_details":
        return t + " payment method currency maximum donation"

    return t


def low_confidence(chunks) -> bool:
    if not chunks:
        return True
    best = float(chunks[0].get("score", 0.0))
    return best < settings.min_retrieval_score


def build_user_history(history_msgs, keep_n: int) -> str:
    users = [m for m in history_msgs if m["role"] == "user"][-keep_n:]
    lines = [f"- {m['content'][:220]}" for m in users]
    return "\n".join(lines)


def build_doc_excerpts(chunks) -> str:
    parts = []
    for c in chunks:
        snippet = truncate_to_tokens(c.get("content", ""), settings.doc_chunk_max_tokens)
        parts.append(f"[Page {c.get('page')}] {snippet}")
    return "\n\n".join(parts)


async def maybe_generate_title_async(conversation_id: str):
    """
    Generate/refresh title after EVERY message.
    No skipping greetings.
    """
    excerpt = mongo_service.should_generate_title(conversation_id, force=True)
    if not excerpt:
        return

    title = await generate_chat_title_async(excerpt)

    # If LLM returns empty/bad title, fallback to last USER message
    if not title or title.strip().lower() in {"new chat", "chat", "conversation", "help"}:
        # fallback: first USER line (most likely latest topic)
        last_user = ""
        for line in reversed(excerpt.splitlines()):
            if line.startswith("USER:"):
                last_user = line.replace("USER:", "").strip()
                break
        if not last_user:
            return
        title = last_user[:60]

    mongo_service.update_conversation_title(conversation_id, title)


@router.post("/start_conversation")
async def start_conversation(req: StartConversationRequest) -> Dict:
    mongo_service.get_or_create_user(req.user_id)
    conv_id = mongo_service.start_conversation(req.user_id)
    return {"conversation_id": conv_id}


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    t0 = time.perf_counter()

    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    mongo_service.get_or_create_user(req.user_id)

    # Ensure conversation exists
    if not req.conversation_id:
        req.conversation_id = mongo_service.start_conversation(req.user_id)
    else:
        conv = mongo_service.conversations.find_one(
            {"conversation_id": req.conversation_id, "user_id": req.user_id}
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

    # Always save user message
    mongo_service.add_message(req.conversation_id, "user", req.message)

    # Greeting shortcut
    if is_greeting(req.message):
        answer = "Assalamualaikum! How can I help you with Daily Sadaqah, donating, refunds, or privacy today?"
        mongo_service.add_message(req.conversation_id, "assistant", answer)
        await maybe_generate_title_async(req.conversation_id)

        logger.info(
            f"chat intent=greeting retr=0.00s total={(time.perf_counter()-t0):.2f}s (greeting-shortcut)"
        )
        return ChatResponse(
            answer=answer,
            conversation_id=req.conversation_id,
            citations=[],
            tokens_used=0,
        )

    intent = classify_intent(req.message)
    user_hist_n, retrieve_k, use_chunks_n = intent_plan(intent)
    style_hint = build_style_hint(intent)
    query_for_search = normalize_query(req.message, intent)

    # Retrieve
    t_retr_start = time.perf_counter()
    chunks = await rag_processor.retrieve_async(query_for_search, retrieve_k)
    t_retr = time.perf_counter() - t_retr_start

    # If retrieval weak -> fallback
    if low_confidence(chunks):
        answer = SUPPORT_FALLBACK
        mongo_service.add_message(req.conversation_id, "assistant", answer)
        await maybe_generate_title_async(req.conversation_id)

        logger.info(
            f"chat intent={intent} retr={t_retr:.2f}s total={(time.perf_counter()-t0):.2f}s (fallback)"
        )
        return ChatResponse(
            answer=answer,
            conversation_id=req.conversation_id,
            citations=[],
            tokens_used=0,
        )

    top_chunks = chunks[: min(use_chunks_n, settings.use_top_chunks)]

    history = mongo_service.get_messages(
        req.conversation_id, limit=settings.max_history_messages
    )
    user_history = build_user_history(history, user_hist_n)
    doc_excerpts = build_doc_excerpts(top_chunks)

    # LLM
    t_llm = 0.0
    try:
        t_llm_start = time.perf_counter()
        llm_result = await generate_answer_async(
            user_history=user_history,
            doc_excerpts=doc_excerpts,
            question=req.message,
            style_hint=style_hint,
        )
        t_llm = time.perf_counter() - t_llm_start

        answer = (llm_result.get("answer") or "").strip()
        tokens_used = int(llm_result.get("tokens_used") or 0)

    except Exception as e:
        logger.exception(f"chat LLM failure: {e}")
        answer = ASSISTANT_ERROR_FALLBACK
        tokens_used = 0

    if not answer:
        answer = ASSISTANT_ERROR_FALLBACK
        tokens_used = 0

    mongo_service.add_message(req.conversation_id, "assistant", answer)
    await maybe_generate_title_async(req.conversation_id)

    citations = [
        {
            "page": c.get("page"),
            "snippet": (c.get("content", "")[:120] + ("..." if len(c.get("content", "")) > 120 else "")),
            "score": round(float(c.get("score", 0.0)), 3),
        }
        for c in top_chunks
    ]

    total = time.perf_counter() - t0
    logger.info(f"chat intent={intent} retr={t_retr:.2f}s llm={t_llm:.2f}s total={total:.2f}s")

    return ChatResponse(
        answer=answer,
        conversation_id=req.conversation_id,
        citations=citations,
        tokens_used=tokens_used,
    )


@router.get("/conversations/{user_id}", response_model=ConversationList)
async def list_conversations(user_id: str):
    convs = mongo_service.get_conversations(user_id)
    return ConversationList(conversations=convs)


@router.get("/messages/{conversation_id}", response_model=MessageList)
async def list_messages(conversation_id: str, user_id: str):
    conv = mongo_service.conversations.find_one(
        {"conversation_id": conversation_id, "user_id": user_id}
    )
    if not conv:
        raise HTTPException(status_code=403, detail="Access denied")

    msgs = mongo_service.get_messages(conversation_id)
    return MessageList(messages=msgs)


@router.post("/admin/rebuild-index")
async def rebuild_index():
    ok = rag_processor.build_index(settings.pdf_path)
    if not ok:
        raise HTTPException(status_code=500, detail="Index rebuild failed")
    return {"status": "success", "chunks": len(rag_processor.metadata)}


@router.post("/admin/backfill_titles/{user_id}")
async def backfill_titles(user_id: str):
    """
    Regenerates titles for conversations that are still 'New Chat'.
    """
    convs = list(
        mongo_service.conversations.find({"user_id": user_id, "title": "New Chat"})
        .sort("updated_at", -1)
        .limit(200)
    )

    updated = 0
    checked = len(convs)

    for c in convs:
        conv_id = c["conversation_id"]

        excerpt = mongo_service.should_generate_title(conv_id, force=True)
        if not excerpt:
            continue

        if "user: init" in excerpt.lower():
            continue

        title = await generate_chat_title_async(excerpt)

        if not title:
            first_user = ""
            for line in excerpt.splitlines():
                if line.startswith("USER:"):
                    candidate = line.replace("USER:", "").strip()
                    if candidate.lower() in ("init", "hi", "hello", "hey") or len(candidate) < 3:
                        continue
                    first_user = candidate
                    break
            if not first_user:
                continue
            title = first_user[:60]

        if title.strip().lower() == "new chat":
            continue

        mongo_service.update_conversation_title(conv_id, title)
        updated += 1

    return {"user_id": user_id, "checked": checked, "updated_titles": updated}