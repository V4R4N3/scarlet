import google.generativeai as genai
from typing import AsyncGenerator, List, Dict
from app.core.config import settings
import json
from pydantic import BaseModel, Field
from google.generativeai import types

genai.configure(api_key=settings.GEMINI_API_KEY)


def _build_history(messages: List[Dict]) -> List[Dict]:
    """
    Convert stored messages into Gemini chat history format.
    messages: list of {"role": "user"|"assistant", "content": "..."}
    """
    history = []
    for msg in messages:
        # Gemini uses "model" not "assistant"
        role = "model" if msg["role"] == "assistant" else "user"
        history.append({"role": role, "parts": [msg["content"]]})
    return history
async def stream_scarlet_response(
    user_message: str,
    history: List[Dict],
    memory_context: str = "",
) -> AsyncGenerator[str, None]:
    """
    Stream Scarlet's response token by token via Gemini.

    Args:
        user_message: the current user input
        history: prior messages in this conversation
        memory_context: injected user memory string for context
    """
    system_prompt = settings.SCARLET_SYSTEM_PROMPT
    if memory_context:
        system_prompt += f"\n\nWhat you know about this user:\n{memory_context}"

    model = genai.GenerativeModel(
        model_name=settings.GEMINI_MODEL,
        system_instruction=system_prompt,
    )

    chat = model.start_chat(history=_build_history(history))

    response = await chat.send_message_async(user_message, stream=True)

    async for chunk in response:
        if chunk.text:
            yield chunk.text
            

# Define the structure you want Gemini to return
class ExtractedMemory(BaseModel):
    key: str = Field(description="A concise snake_case identifier for the memory, e.g., 'coding_goal', 'bedtime_routine'")
    value: str = Field(description="The specific fact, preference, or goal details provided by the user.")
    sensitivity_flag: bool = Field(description="True if this involves highly personal/sensitive topics like mental health struggles, deep failures, or intense personal loss.")

class MemoryExtractionPayload(BaseModel):
    memories: List[ExtractedMemory]

async def extract_memories_from_chat(user_message: str, assistant_message: str) -> List[dict]:
    """Analyzes the latest chat exchange to extract new or updated user facts."""
    
    extraction_prompt = f"""
    You are an advanced background extraction system for a high-performance productivity coach.
    Analyze the following recent conversation exchange between the User and the Assistant (Scarlet).
    Identify any new, long-term, or updated facts about the user's goals, schedules, blockers, preferences, or identity.
    Ignore temporary complaints or transient statements. Only extract persistent structural facts.

    User: {user_message}
    Assistant: {assistant_message}
    """

    model = genai.GenerativeModel(model_name=settings.GEMINI_MODEL)
    
    # Force Gemini to return a clean JSON list matching our schema
    response = await model.generate_content_async(
        extraction_prompt,
        generation_config=types.GenerationConfig(
            response_mime_type="application/json",
            response_schema=MemoryExtractionPayload,
            temperature=0.1,  # Low temperature for precise extraction
        ),
    )

    if not response.text:
        return []

    try:
        data = json.loads(response.text)
        return data.get("memories", [])
    except json.JSONDecodeError:
        return []