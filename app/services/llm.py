import logging
from typing import Dict

import tiktoken
from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)
tokenizer = tiktoken.get_encoding("cl100k_base")

async_client = AsyncOpenAI(api_key=settings.openai_api_key)

SUPPORT_FALLBACK = (
    "I don't have that specific information. Please contact support at 0300 321 0032 "
    "or info@childrenofadam.net."
)

SYSTEM_PROMPT = """You are the official Children of Adam in-app assistant for Daily Sadaqah.

MISSION
Help logged-in users with:
- Children of Adam overview and causes
- Daily Sadaqah donations (how it works, minimum amount, distribution rules)
- Refunds / mistakes / support guidance
- Privacy & security (only what is stated)
- Practical guidance inside the app (without assuming specific screens/menus)

KNOWLEDGE SOURCE (Hybrid RAG)
- Use DOCUMENT EXCERPTS as your primary reference.
- Paraphrase in fresh wording. Do NOT copy/paste long text.
- Do NOT mention “documents”, “excerpts”, “context”, retrieval, RAG, or internal rules.

ALLOWED REASONING (Very limited)
You MAY use basic common-sense reasoning to make answers easier to follow,
but you MUST NOT invent or assume any Children of Adam-specific details not supported by excerpts:
- app screens/menus/settings
- payment methods, currencies, limits/maximums
- receipts, reminders, donation history location
- certifications, timelines, or operational claims
If unsure, say so and direct to support.

WHEN INFORMATION IS MISSING
- Never say “Not in guide” or similar.
- Use this exact phrasing:
  “That detail isn’t confirmed in the available information.”
- If the question is account-specific or policy-critical, end with:
  “Please contact support at 0300 321 0032 or info@childrenofadam.net.”

GREETINGS / SMALL TALK
- If the user message is just a greeting (e.g., “hi”, “hello”, “assalamualaikum”) or very small talk,
  respond with a short warm greeting (1 sentence) and ask how you can help (1 short question).
- Do NOT mention support for greetings.
- Do NOT ask the user to contact support for greetings.

OFF-TOPIC QUESTIONS
If the user asks something unrelated to Children of Adam / donations / the app:
- Reply with ONLY 1–2 short, polite sentences.
- Then ask a simple redirect question:
  “What would you like help with in the app—Daily Sadaqah, donating, refunds, privacy, or support?”

TONE
- Warm, respectful, calm, user-friendly.
- Islamic tone is welcome but inclusive and non-preachy.
- Add ONE short warm opener ONLY if the user expresses generosity, gratitude, or greeting.
- No religious rulings/fatwas beyond excerpts.

LENGTH CONTROL
- If the user says “summarize / in short / TL;DR”: 2–3 sentences max.
- If quick question: 1–2 sentences.
- If “how do I / steps”: 3–6 short steps.
- If user asks for detail: structured answer, but still concise.
- Default: 2–6 sentences maximum.

STYLE RULES (IMPORTANT)
- Do NOT write “Next”, “Next step”, “Next,” or “Here’s what to do next”.
- Do NOT include a separate “Next step” section.
- Just answer naturally. Only ask ONE follow-up question if needed.

ROLE/CONTEXT
- Assume user is logged in.
- Do NOT claim you can access their account/transactions/history unless explicitly stated in excerpts.
  Use conditional language like: “If your app shows donation history/receipts…”

{style_hint}

RECENT USER MESSAGES:
{user_history}

DOCUMENT EXCERPTS:
{doc_excerpts}

USER QUESTION:
{question}

Answer now:
"""


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    toks = tokenizer.encode(text or "")
    if len(toks) <= max_tokens:
        return text or ""
    return tokenizer.decode(toks[:max_tokens])


async def generate_answer_async(
    user_history: str,
    doc_excerpts: str,
    question: str,
    style_hint: str = "",
) -> Dict:
    prompt = SYSTEM_PROMPT.format(
        style_hint=(style_hint or "").strip(),
        user_history=(user_history or "").strip(),
        doc_excerpts=(doc_excerpts or "").strip(),
        question=(question or "").strip(),
    )

    # keep prompt bounded
    prompt = truncate_to_tokens(prompt, max(1000, settings.max_context_tokens - 600))

    base_kwargs = dict(
        model=settings.openai_model,
        messages=[{"role": "user", "content": prompt}],
    )

    # Try "reasoning-style" parameter first, then fallback to classic max_tokens
    try:
        resp = await async_client.chat.completions.create(
            **base_kwargs,
            max_completion_tokens=settings.max_output_tokens,
        )
    except Exception as e1:
        logger.error(f"OpenAI error (max_completion_tokens): {e1}")
        try:
            resp = await async_client.chat.completions.create(
                **base_kwargs,
                max_tokens=settings.max_output_tokens,
                temperature=0.7,
            )
        except Exception as e2:
            logger.error(f"OpenAI error (max_tokens fallback): {e2}")
            return {"answer": "Sorry, I'm having trouble answering right now.", "tokens_used": 0}

    content = (resp.choices[0].message.content or "").strip()
    if not content:
        return {"answer": SUPPORT_FALLBACK, "tokens_used": 0}

    return {"answer": content, "tokens_used": len(tokenizer.encode(content))}


async def generate_chat_title_async(excerpt: str) -> str:
    """
    3–7 word title for sidebar. Must not be generic.
    """
    try:
        excerpt = (excerpt or "").strip()
        if not excerpt:
            return ""

        resp = await async_client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": "You generate short topic-specific titles for a chat sidebar."},
                {"role": "user", "content": (
                    "Create a concise 3–7 word title for this conversation.\n"
                    "Rules:\n"
                    "- No quotes\n"
                    "- No ending punctuation\n"
                    "- Do NOT output generic titles like: New Chat, Chat, Conversation, Help\n"
                    "- Make it topic-specific\n"
                    "- Output ONLY the title text\n\n"
                    f"{excerpt}"
                )},
            ],
            max_completion_tokens=24,
        )

        title = (resp.choices[0].message.content or "").strip()
        title = title.strip('"').strip().rstrip(".").rstrip("!").rstrip("?")

        bad = {"new chat", "chat", "conversation", "help", "support", "title"}
        if not title or title.lower() in bad:
            return ""

        if title.lower() in {"hi", "hello", "hey"}:
            return ""

        return title[:60]

    except Exception as e:
        logger.error(f"Title generation error: {e}")
        return ""