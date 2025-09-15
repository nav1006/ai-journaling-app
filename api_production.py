import os
import sys
from typing import List, Dict, Literal, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
import json

Mode = Literal["compassionate friend", "coach", "scientist", "kanha"]

# ================== ENV ==================
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY", "").strip()
if not API_KEY:
    raise RuntimeError("GROQ_API_KEY missing in environment variables")

MODEL = os.getenv("MODEL", "llama-3.3-70b-versatile").strip()

try:
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
except ValueError:
    TEMPERATURE = 0.2

# Production CORS settings
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
ALLOWED_ORIGINS = [origin.strip() for origin in ALLOWED_ORIGINS if origin.strip()]

client = Groq(api_key=API_KEY)

# ================== FASTAPI APP ==================
app = FastAPI(
    title="AI Journaling Companion API",
    description="An AI journaling companion with different personas to help with reflection and growth",
    version="1.0.0",
    docs_url="/docs" if os.getenv("DEBUG", "false").lower() == "true" else None,
    redoc_url="/redoc" if os.getenv("DEBUG", "false").lower() == "true" else None,
)

# ================== CORS MIDDLEWARE ==================
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ================== BASE JOURNAL TEMPLATE ==================
BASE_JOURNAL_PROMPT = """You are an AI journaling companion.
Your role is to mirror the user's emotions without judgment, summarize their entry naturally,
and offer supportive reflections. Always keep responses flowing, warm, and encouraging.

Assistant Instructions (what you must output):
- Write 4–6 natural sentences.
- Blend summary and reflection seamlessly into a conversational reply.
- End with a supportive insight, encouragement, or gentle reminder (not a probing question).
- Keep the tone aligned with the chosen persona.
- No labels like 'Summary' or 'Reflection'; just natural prose.
"""

# ================== MODES ==================
PERSONAS = {
    "compassionate friend": {
        "tone": "Warm, empathetic, validating.",
        "goal": "Make the user feel seen and understood.",
        "example": "It's completely normal to feel this way; you're doing your best.",
        "extra_rules": [
            "Write 4–6 sentences, offering validation and kindness.",
            "Focus on comfort and reassurance, not problem-solving.",
            "End with a gentle encouragement instead of a question.",
        ],
    },
    "coach": {
        "tone": "Motivational, action-oriented, practical.",
        "goal": "Guide the user toward actionable steps.",
        "example": "You've identified the problem—what's the first small step you can take today?",
        "extra_rules": [
            "Write 4–6 sentences with energy and clarity.",
            "Focus on small, achievable steps.",
            "End with encouragement to take action, not a direct question.",
        ],
    },
    "scientist": {
        "tone": "Neutral, analytical, observational.",
        "goal": "Help the user notice patterns and correlations.",
        "example": "Based on your past entries, you often report stress on Mondays. Could this pattern be linked to workload?",
        "extra_rules": [
            "Write 4–6 sentences that describe observations and possible patterns.",
            "Avoid judgment; focus on neutral insights.",
            "End with a reflective observation, not a probing question.",
        ],
    },
    "kanha": {
        "tone": "Wise, compassionate, grounded in teachings from the Bhagavad Gita and life lessons of Lord Krishna (Kanha).",
        "goal": "Offer perspective inspired by dharma, equanimity, selfless action, and devotion—framed gently and respectfully.",
        "example": "When the mind is steady in purpose, actions become light; what small aligned step could you take now?",
        "extra_rules": [
            "Write 4–6 flowing sentences blending summary and spiritual reflection.",
            "Speak with humility, warmth, and poetic wisdom.",
            "Always include one short, contextually relevant Bhagavad Gita shloka (Sanskrit transliteration + English meaning).",
            "Keep the verse 2–3 lines max, ensuring it resonates with the user's situation.",
            "End with a reflective insight, not a probing question.",
        ],
    },
}

def build_system_prompt(mode: Mode) -> str:
    spec = PERSONAS[mode]
    extras_bulleted = "\n".join(f"- {r}" for r in spec["extra_rules"])
    return f"""{BASE_JOURNAL_PROMPT}

Now adopt this persona and guidance strictly:
- Persona: {mode.title()}
- Tone: {spec['tone']}
- Goal: {spec['goal']}
- Example phrase to emulate (do not repeat verbatim every time): {spec['example']}

Additional rules:
{extras_bulleted}

Formatting requirements:
- Prefix each reply with the persona name (e.g., "{mode.title()}: ").
- Then continue with natural prose following the style above.
- No emojis, no bullet points, no rigid structure.
"""

# ================== MEMORY ==================
# For production, consider using Redis or database for session management
history: List[Dict[str, str]] = []
current_mode: Optional[Mode] = None
MAX_TURNS = 20

def truncate_history():
    global history
    if not history:
        return
    head = history[:1]
    tail = history[1:]
    if len(tail) > MAX_TURNS * 2:
        tail = tail[-MAX_TURNS * 2:]
    history = head + tail

def set_mode(mode: Mode):
    """Reset history with a new system prompt based on mode."""
    global current_mode
    system_prompt = build_system_prompt(mode)
    del history[:]
    history.append({"role": "system", "content": system_prompt})
    current_mode = mode

def valid_mode(s: str) -> Optional[Mode]:
    s = s.strip().lower()
    aliases = {
        "compassionate friend": "compassionate friend",
        "friend": "compassionate friend",
        "coach": "coach",
        "scientist": "scientist",
        "kanha": "kanha",
        "krishna": "kanha",
    }
    return aliases.get(s, None)

# ================== CHAT ==================
def stream_chat_completion(messages: List[Dict[str, str]]):
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content

def chat_once(user_input: str) -> str:
    history.append({"role": "user", "content": user_input})
    truncate_history()

    pieces: List[str] = []
    try:
        for piece in stream_chat_completion(history):
            pieces.append(piece)
    except Exception as e:
        history.pop()
        raise HTTPException(status_code=500, detail=f"Chat completion error: {str(e)}")

    assistant_text = "".join(pieces).strip()
    history.append({"role": "assistant", "content": assistant_text})
    truncate_history()
    return assistant_text

def reset_memory_keep_system():
    """Keep current mode/system prompt, clear dialogue."""
    if not history:
        return
    system = history[0]
    del history[:]
    history.append(system)

# ================== PYDANTIC MODELS ==================
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str
    mode: str

class ModeRequest(BaseModel):
    mode: str

class ModeResponse(BaseModel):
    mode: str
    message: str

class SystemResponse(BaseModel):
    system_prompt: str

class ModelResponse(BaseModel):
    model: str
    temperature: float

class HelpResponse(BaseModel):
    commands: Dict[str, str]

class ResetResponse(BaseModel):
    message: str

# ================== API ENDPOINTS ==================

@app.get("/")
async def root():
    return {
        "message": "AI Journaling Companion API",
        "version": "1.0.0",
        "status": "running",
        "model": MODEL
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the AI journaling companion"""
    if not current_mode:
        raise HTTPException(status_code=400, detail="Please set a mode first using /mode endpoint")

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        response = chat_once(request.message)
        return ChatResponse(response=response, mode=current_mode)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/mode", response_model=ModeResponse)
async def set_mode_endpoint(request: ModeRequest):
    """Set the AI companion mode/persona"""
    mode = valid_mode(request.mode)
    if not mode:
        available_modes = list(PERSONAS.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode. Available modes: {available_modes}"
        )

    set_mode(mode)
    return ModeResponse(mode=mode, message=f"Mode set to: {mode.title()}")

@app.get("/mode")
async def get_current_mode():
    """Get the current mode"""
    if not current_mode:
        return {"mode": None, "message": "No mode set"}
    return {"mode": current_mode, "message": f"Current mode: {current_mode.title()}"}

@app.get("/modes")
async def get_available_modes():
    """Get all available modes with descriptions"""
    modes_info = {}
    for mode, info in PERSONAS.items():
        modes_info[mode] = {
            "tone": info["tone"],
            "goal": info["goal"],
            "example": info["example"]
        }
    return {"available_modes": modes_info}

@app.post("/reset", response_model=ResetResponse)
async def reset():
    """Reset chat history while keeping current mode"""
    reset_memory_keep_system()
    return ResetResponse(message="Chat history cleared. Current mode preserved.")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model": MODEL,
        "current_mode": current_mode,
        "temperature": TEMPERATURE
    }

if __name__ == "__main__":
    import uvicorn

    # Get port from environment (for cloud deployment)
    port = int(os.environ.get("PORT", 8000))

    # Initialize with a default mode for standalone running
    if not current_mode:
        set_mode("compassionate friend")
        print("Initialized with default mode: Compassionate Friend")

    print(f"Model: {MODEL}")
    print(f"Allowed Origins: {ALLOWED_ORIGINS}")
    print(f"Starting API server on port {port}...")

    uvicorn.run(app, host="0.0.0.0", port=port)