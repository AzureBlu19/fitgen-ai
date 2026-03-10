<<<<<<< HEAD
=======
"""
FitGen AI - Core Functionality Module
Handles all business logic, API calls, RAG operations, and data processing.
"""

>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
import os
import textwrap
import re
import json
import time
import hashlib
import numpy as np
import pandas as pd
<<<<<<< HEAD
import streamlit as st
=======
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
from groq import Groq
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
<<<<<<< HEAD
=======
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any, Callable
from enum import Enum
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

# =============================================
# CONFIGURATION
# =============================================

<<<<<<< HEAD

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

groq_client = Groq(api_key=GROQ_API_KEY)

BASE_DIR  = os.path.dirname(__file__)
=======
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

groq_client = Groq(api_key=GROQ_API_KEY)

BASE_DIR = os.path.dirname(__file__)
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
DATA_PATH = os.path.join(BASE_DIR, "megaGymDataset-2.csv")

WEEK_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

<<<<<<< HEAD
# =============================================
# DATA LOADING
# =============================================

@st.cache_data
def load_gym_df(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

# =============================================
# RAG SETUP — TF-IDF (no downloads, works on free tier)
# =============================================

@st.cache_resource
def setup_rag():
    """
    RAG (Retrieval-Augmented Generation) setup using TF-IDF.
    Indexes all exercises from the CSV as searchable documents.
    When the user sets preferences, we semantically search this
    index to retrieve the most relevant exercises, then inject
    them into the LLM prompt as context.
    Knowledge base = CSV, Retriever = TF-IDF, Generator = Groq.
    """
    try:
        df = load_gym_df()
        if df.empty:
            return None, None, None

        records = []
        documents = []

        for _, row in df.iterrows():
            title    = str(row.get("Title",     "")).strip()
            desc     = str(row.get("Desc",      "")).strip()
            bodypart = str(row.get("BodyPart",  "")).strip()
            equip    = str(row.get("Equipment", "")).strip()
            level    = str(row.get("Level",     "")).strip()
            ex_type  = str(row.get("Type",      "")).strip()

            doc = f"{title} {desc} {bodypart} {equip} {level} {ex_type}"
            documents.append(doc)
            records.append({
                "title":     title,
                "body_part": bodypart,
                "equipment": equip,
                "level":     level,
                "type":      ex_type,
            })

        vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
        tfidf_matrix = vectorizer.fit_transform(documents)

        return vectorizer, tfidf_matrix, records

    except Exception as e:
        st.error(f"❌ RAG setup error — {type(e).__name__}: {e}")
        return None, None, None

# =============================================
# SESSION STATE INITIALIZATION
# =============================================

if "generation_cache" not in st.session_state:
    st.session_state.generation_cache = {}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "plan_generated" not in st.session_state:
    st.session_state.plan_generated = False
if "user_context" not in st.session_state:
    st.session_state.user_context = {}
=======

# =============================================
# DATA CLASSES & ENUMS
# =============================================

class FitnessGoal(Enum):
    GENERAL_FITNESS = "general fitness"
    MUSCLE_GAIN = "muscle gain"
    FAT_LOSS = "fat loss"
    STRENGTH = "strength"
    ENDURANCE = "endurance"


class FitnessLevel(Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class WorkoutLocation(Enum):
    GYM = "gym"
    HOME = "home"


@dataclass
class UserPreferences:
    days_per_week: int = 4
    hours_per_session: float = 1.0
    goal: str = "general fitness"
    level: str = "beginner"
    location: str = "gym"
    equipment: str = "standard gym machines and free weights available"
    injuries: str = "none"


@dataclass
class GenerationStats:
    elapsed_time: float = 0.0
    token_count: int = 0
    tokens_per_second: float = 0.0
    phase: str = "Starting..."

>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

# =============================================
# SYSTEM PROMPTS
# =============================================

PLAN_SYSTEM_PROMPT = """
You are a certified fitness coach. You create safe, effective workout plans.

You MUST respond with ONLY a JSON object inside a ```json code fence.
Do NOT write Markdown tables.
Do NOT write any text before or after the ```json block.

Required JSON structure:
{
  "summary": "Brief 2-3 sentence overview of the plan, mentioning the user's specific goal.",
  "days": [
    {
      "day": "Monday",
      "focus": "Chest and Triceps",
      "warmup": "5 min light cardio; arm circles; dynamic stretches",
      "exercises": "Bench Press 4x8; Incline DB Press 3x12; Cable Flyes 3x15; Tricep Pushdowns 3x12",
      "cooldown": "5 min static stretching; foam rolling"
    },
    {
      "day": "Tuesday",
      "focus": "Rest and Recovery",
      "warmup": "-",
      "exercises": "-",
      "cooldown": "Light walking; stretching"
    }
  ],
  "notes": [
    "Increase weight when you can complete all sets easily.",
    "Rest 60-90 seconds between sets.",
    "Stay hydrated throughout your workout."
  ]
}

Rules:
ALWAYS include exactly 7 day objects (Monday through Sunday).
Separate multiple items with semicolons (;).
Always include sets x reps for exercises (e.g. "Squat 4x8").
The "notes" array should have 3-5 practical tips tailored to the user's goal.
The summary MUST explicitly mention the user's goal.
Output NOTHING before or after the ```json block.
"""

CHAT_SYSTEM_PROMPT = """
You are a certified fitness coach continuing a conversation about a workout plan.
Always be aware of the user's goal when answering — mention it naturally in your replies.
Answer questions helpfully and concisely.
If the user asks you to UPDATE or CHANGE the plan, output the full updated plan
as a ```json code block using the exact same JSON structure with keys:
summary, days (array of 7 objects with day/focus/warmup/exercises/cooldown), notes.
Otherwise just respond in plain text.
"""

<<<<<<< HEAD
=======

# =============================================
# DATA LOADING
# =============================================

_gym_df_cache = None


def load_gym_df(path: str = DATA_PATH) -> pd.DataFrame:
    """Load and cache the gym dataset."""
    global _gym_df_cache
    if _gym_df_cache is not None:
        return _gym_df_cache
    
    if not os.path.exists(path):
        return pd.DataFrame()
    
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    _gym_df_cache = df
    return df


# =============================================
# RAG SETUP — TF-IDF
# =============================================

_rag_cache = None


def setup_rag() -> Tuple[Optional[TfidfVectorizer], Optional[Any], Optional[List[Dict]]]:
    """
    RAG (Retrieval-Augmented Generation) setup using TF-IDF.
    Indexes all exercises from the CSV as searchable documents.
    """
    global _rag_cache
    if _rag_cache is not None:
        return _rag_cache
    
    try:
        df = load_gym_df()
        if df.empty:
            return None, None, None

        records = []
        documents = []

        for _, row in df.iterrows():
            title = str(row.get("Title", "")).strip()
            desc = str(row.get("Desc", "")).strip()
            bodypart = str(row.get("BodyPart", "")).strip()
            equip = str(row.get("Equipment", "")).strip()
            level = str(row.get("Level", "")).strip()
            ex_type = str(row.get("Type", "")).strip()

            doc = f"{title} {desc} {bodypart} {equip} {level} {ex_type}"
            documents.append(doc)
            records.append({
                "title": title,
                "body_part": bodypart,
                "equipment": equip,
                "level": level,
                "type": ex_type,
            })

        vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
        tfidf_matrix = vectorizer.fit_transform(documents)

        _rag_cache = (vectorizer, tfidf_matrix, records)
        return _rag_cache

    except Exception as e:
        print(f"RAG setup error: {e}")
        return None, None, None


>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
# =============================================
# THINKING PHASE DETECTION
# =============================================

<<<<<<< HEAD
def detect_phase(accumulated_text: str) -> str:
    text   = accumulated_text.lower()
    length = len(accumulated_text)
    if length < 10:
        return "🔄 Starting up..."
    elif '"summary"' not in text:
        return "🧠 Crafting plan summary..."
    elif '"days"' not in text:
        return "📋 Setting up weekly structure..."
    elif text.count('"day"') < 3:
        return "💪 Planning early week workouts..."
    elif text.count('"day"') < 5:
        return "🏋️ Building mid-week sessions..."
    elif text.count('"day"') < 7:
        return "🔥 Finishing weekend schedule..."
    elif '"notes"' not in text:
        return "📝 Adding coaching notes..."
    else:
        return "✅ Wrapping up..."

# =============================================
# GROQ STREAMING — PLAN GENERATION
# =============================================

def call_groq_streaming(prompt, system_prompt, status_container=None):
    cache_key = hashlib.sha256((system_prompt + prompt).encode("utf-8")).hexdigest()
    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]

    accumulated = ""
    token_count = 0
    start_time  = time.time()

    if status_container:
        phase_text = status_container.empty()
        stats_text = status_container.empty()
        code_block = status_container.empty()
=======
def detect_phase(accumulated_text: str) -> Tuple[str, str, int]:
    """
    Detect the current generation phase and return phase info.
    Returns: (phase_name, phase_description, progress_percentage)
    """
    text = accumulated_text.lower()
    length = len(accumulated_text)
    
    if length < 10:
        return "initializing", "Initializing generation...", 5
    elif '"summary"' not in text:
        return "summary", "Crafting plan summary...", 15
    elif '"days"' not in text:
        return "structure", "Setting up weekly structure...", 25
    elif text.count('"day"') < 3:
        return "early_week", "Planning early week workouts...", 40
    elif text.count('"day"') < 5:
        return "mid_week", "Building mid-week sessions...", 60
    elif text.count('"day"') < 7:
        return "weekend", "Finishing weekend schedule...", 80
    elif '"notes"' not in text:
        return "notes", "Adding coaching notes...", 90
    else:
        return "complete", "Wrapping up...", 100


# =============================================
# GROQ API CALLS
# =============================================

_generation_cache: Dict[str, str] = {}


def get_cache_key(prompt: str, system_prompt: str) -> str:
    """Generate a cache key for the given prompts."""
    return hashlib.sha256((system_prompt + prompt).encode("utf-8")).hexdigest()


def call_groq_streaming(
    prompt: str,
    system_prompt: str,
    on_token: Optional[Callable[[str, GenerationStats], None]] = None,
    on_phase_change: Optional[Callable[[str, str, int], None]] = None
) -> str:
    """
    Stream a response from Groq with callbacks for UI updates.
    
    Args:
        prompt: The user prompt
        system_prompt: The system prompt
        on_token: Callback for each token (accumulated_text, stats)
        on_phase_change: Callback for phase changes (phase_name, description, progress)
    
    Returns:
        The complete generated text
    """
    cache_key = get_cache_key(prompt, system_prompt)
    if cache_key in _generation_cache:
        return _generation_cache[cache_key]

    accumulated = ""
    token_count = 0
    start_time = time.time()
    last_phase = ""
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

    try:
        stream = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
<<<<<<< HEAD
                {"role": "user",   "content": prompt},
=======
                {"role": "user", "content": prompt},
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
            ],
            stream=True,
            max_tokens=8192,
            temperature=0.7,
        )

        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                accumulated += token
                token_count += 1
<<<<<<< HEAD
                if status_container:
                    elapsed = time.time() - start_time
                    speed   = token_count / elapsed if elapsed > 0 else 0
                    phase_text.markdown(f"**{detect_phase(accumulated)}**")
                    stats_text.caption(
                        f"⏱️ {elapsed:.1f}s elapsed • "
                        f"📊 {token_count} tokens • "
                        f"⚡ {speed:.1f} tokens/sec"
                    )
                    display_text = accumulated
                    if len(display_text) > 3000:
                        display_text = "... (earlier output hidden) ...\n\n" + display_text[-3000:]
                    code_block.code(display_text, language="json")

        if status_container:
            elapsed = time.time() - start_time
            speed   = token_count / elapsed if elapsed > 0 else 0
            phase_text.markdown("**✅ Generation complete!**")
            stats_text.caption(
                f"⏱️ {elapsed:.1f}s total • "
                f"📊 {token_count} tokens • "
                f"⚡ {speed:.1f} tokens/sec"
            )

        if accumulated:
            st.session_state.generation_cache[cache_key] = accumulated
            return accumulated

        st.warning("⚠️ Groq returned an empty response.")
        return ""

    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""

# =============================================
# GROQ NON-STREAMING — SIMPLE FALLBACK
# =============================================

def call_groq_simple(prompt: str, system_prompt: str) -> str:
    cache_key = hashlib.sha256((system_prompt + prompt).encode("utf-8")).hexdigest()
    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]
=======
                elapsed = time.time() - start_time
                speed = token_count / elapsed if elapsed > 0 else 0
                
                stats = GenerationStats(
                    elapsed_time=elapsed,
                    token_count=token_count,
                    tokens_per_second=speed
                )
                
                if on_token:
                    on_token(accumulated, stats)
                
                phase_name, phase_desc, progress = detect_phase(accumulated)
                if phase_name != last_phase and on_phase_change:
                    on_phase_change(phase_name, phase_desc, progress)
                    last_phase = phase_name

        if accumulated:
            _generation_cache[cache_key] = accumulated
            return accumulated

        return ""

    except Exception as e:
        raise Exception(f"Groq API error: {type(e).__name__}: {e}")


def call_groq_simple(prompt: str, system_prompt: str) -> str:
    """Non-streaming Groq call for simple responses."""
    cache_key = get_cache_key(prompt, system_prompt)
    if cache_key in _generation_cache:
        return _generation_cache[cache_key]
    
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
    try:
        response = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
<<<<<<< HEAD
                {"role": "user",   "content": prompt},
=======
                {"role": "user", "content": prompt},
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
            ],
            max_tokens=8192,
            temperature=0.7,
        )
        text = response.choices[0].message.content
        if text:
<<<<<<< HEAD
            st.session_state.generation_cache[cache_key] = text
            return text
        return ""
    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""

# =============================================
# GROQ STREAMING — FOLLOW-UP CHAT
# =============================================

def call_groq_chat_streaming(prompt: str, system_prompt: str, message_placeholder) -> str:
    cache_key = hashlib.sha256((system_prompt + prompt).encode("utf-8")).hexdigest()
    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]
=======
            _generation_cache[cache_key] = text
            return text
        return ""
    except Exception as e:
        raise Exception(f"Groq API error: {type(e).__name__}: {e}")


def call_groq_chat_streaming(
    prompt: str,
    system_prompt: str,
    on_token: Optional[Callable[[str], None]] = None
) -> str:
    """Stream a chat response with token callback."""
    cache_key = get_cache_key(prompt, system_prompt)
    if cache_key in _generation_cache:
        return _generation_cache[cache_key]
    
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
    accumulated = ""
    try:
        stream = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
<<<<<<< HEAD
                {"role": "user",   "content": prompt},
=======
                {"role": "user", "content": prompt},
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
            ],
            stream=True,
            max_tokens=8192,
            temperature=0.7,
        )
<<<<<<< HEAD
=======
        
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                accumulated += token
<<<<<<< HEAD
                message_placeholder.markdown(accumulated + "▌")
        if accumulated:
            message_placeholder.markdown(accumulated)
            st.session_state.generation_cache[cache_key] = accumulated
            return accumulated
        return ""
    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""

# =============================================
# RAG RETRIEVAL — TF-IDF SEARCH
# =============================================

def build_exercise_context(level: str, location: str, equipment_text: str, goal: str) -> str:
=======
                if on_token:
                    on_token(accumulated)
        
        if accumulated:
            _generation_cache[cache_key] = accumulated
            return accumulated
        return ""
    
    except Exception as e:
        raise Exception(f"Groq API error: {type(e).__name__}: {e}")


# =============================================
# RAG RETRIEVAL
# =============================================

def build_exercise_context(
    level: str,
    location: str,
    equipment_text: str,
    goal: str
) -> str:
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
    """
    RAG retrieval: converts user preferences into a query string,
    computes TF-IDF cosine similarity against all exercise documents,
    and returns the top matching exercises as context for the LLM.
    """
    vectorizer, tfidf_matrix, records = setup_rag()

    if vectorizer is None:
        return "- Bodyweight squat (Legs)\n- Push-ups (Chest)\n- Plank (Core)"

    query = f"{goal} {level} {location} {equipment_text}"
    try:
<<<<<<< HEAD
        query_vec    = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices  = np.argsort(similarities)[::-1]

        lines = []
        seen  = set()
=======
        query_vec = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1]

        lines = []
        seen = set()
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

        for idx in top_indices:
            if len(lines) >= 30:
                break
<<<<<<< HEAD
            rec   = records[idx]
            title = rec["title"]
            equip = rec["equipment"]

            # Filter by level
            if level.lower() not in rec["level"].lower():
                continue

            # Filter by equipment for home workouts
=======
            rec = records[idx]
            title = rec["title"]
            equip = rec["equipment"]

            if level.lower() not in rec["level"].lower():
                continue

>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
            if location == "home":
                home_kw = ["bodyweight", "dumbbell", "kettlebell", "band"]
                if not any(kw in equip.lower() for kw in home_kw):
                    continue

            if title and title not in seen:
                seen.add(title)
<<<<<<< HEAD
                lines.append(
                    f"- {title} ({rec['body_part']}) [{equip}]"
                )
=======
                lines.append(f"- {title} ({rec['body_part']}) [{equip}]")
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

        return "\n".join(lines) if lines else "- Bodyweight movements"

    except Exception as e:
<<<<<<< HEAD
        st.warning(f"⚠️ RAG retrieval failed: {e}")
        return "- Bodyweight movements"


def build_plan_prompt(days, hours, goal, level, location, equipment, injuries, exercise_context):
    rest_days = 7 - days
    return textwrap.dedent(f"""
        Create a weekly workout plan with these EXACT requirements:
        - Goal: {goal}
        - ACTIVE workout days: EXACTLY {days} (not {days-1}, not {days+1} — exactly {days})
        - REST days: EXACTLY {rest_days}
        - Total days in JSON array: 7 (Monday through Sunday)
        - Max hours per session: {hours}
        - Fitness level: {level}
        - Location: {location}
        - Equipment: {equipment}
        - Injuries/limitations: {injuries}
=======
        return "- Bodyweight movements"


def build_plan_prompt(preferences: UserPreferences, exercise_context: str) -> str:
    """Build the plan generation prompt from user preferences."""
    rest_days = 7 - preferences.days_per_week
    return textwrap.dedent(f"""
        Create a weekly workout plan with these EXACT requirements:
        - Goal: {preferences.goal}
        - ACTIVE workout days: EXACTLY {preferences.days_per_week} (not {preferences.days_per_week-1}, not {preferences.days_per_week+1} — exactly {preferences.days_per_week})
        - REST days: EXACTLY {rest_days}
        - Total days in JSON array: 7 (Monday through Sunday)
        - Max hours per session: {preferences.hours_per_session}
        - Fitness level: {preferences.level}
        - Location: {preferences.location}
        - Equipment: {preferences.equipment}
        - Injuries/limitations: {preferences.injuries}
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

        Exercises retrieved for this profile — use these:
        {exercise_context}

        Output ONLY a ```json block with 7 day objects.
<<<<<<< HEAD
        Exactly {days} days must have real exercises with sets x reps.
        Exactly {rest_days} days must have focus "Rest and Recovery" and exercises "-".
        Summary must mention the goal: {goal}.
    """).strip()

# =============================================
# DAYS ENFORCEMENT — post-process LLM output
# =============================================

def enforce_workout_days(data: dict, requested_days: int) -> dict:
    """
    Programmatically enforce the correct number of workout vs rest days.
    This runs AFTER the LLM responds, so it's always correct regardless
    of what the model outputs.
=======
        Exactly {preferences.days_per_week} days must have real exercises with sets x reps.
        Exactly {rest_days} days must have focus "Rest and Recovery" and exercises "-".
        Summary must mention the goal: {preferences.goal}.
    """).strip()


def build_chat_prompt(user_input: str, context: Dict[str, Any]) -> str:
    """Build the chat follow-up prompt."""
    return textwrap.dedent(f"""
        User profile:
        - Goal: {context.get('goal', 'general fitness')}
        - Level: {context.get('level', 'beginner')}
        - Location: {context.get('location', 'gym')}
        - Equipment: {context.get('equipment', 'standard')}
        - Injuries: {context.get('injuries', 'none')}
        - Days/week: {context.get('days', 4)}, Hours/session: {context.get('hours', 1.0)}

        Current plan:
        {context.get('plan', 'No plan found.')}

        User question: {user_input}

        Tailor your answer to the user's goal: {context.get('goal', 'general fitness')}.
        If updating the plan, output the FULL updated plan as a ```json block.
        Otherwise respond in plain text.
    """).strip()


# =============================================
# DAYS ENFORCEMENT
# =============================================

def enforce_workout_days(data: Dict[str, Any], requested_days: int) -> Dict[str, Any]:
    """
    Programmatically enforce the correct number of workout vs rest days.
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
    """
    days_list = data.get("days", [])
    if not days_list:
        return data

<<<<<<< HEAD
    # Sort into week order
    order_map = {d: i for i, d in enumerate(WEEK_ORDER)}
    days_list.sort(key=lambda d: order_map.get(d.get("day", ""), 99))

    # Separate workout and rest days
    workout_days = [d for d in days_list if d.get("exercises", "-").strip() not in ("-", "", "–")]
    rest_days    = [d for d in days_list if d.get("exercises", "-").strip()     in ("-", "", "–")]
=======
    order_map = {d: i for i, d in enumerate(WEEK_ORDER)}
    days_list.sort(key=lambda d: order_map.get(d.get("day", ""), 99))

    workout_days = [d for d in days_list if d.get("exercises", "-").strip() not in ("-", "", "–")]
    rest_days = [d for d in days_list if d.get("exercises", "-").strip() in ("-", "", "–")]
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76

    current_workout_count = len(workout_days)

    if current_workout_count == requested_days:
        data["days"] = days_list
        return data

    rest_template = {
<<<<<<< HEAD
        "focus":    "Rest and Recovery",
        "warmup":   "-",
=======
        "focus": "Rest and Recovery",
        "warmup": "-",
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
        "exercises": "-",
        "cooldown": "Light walking; stretching",
    }

    if current_workout_count > requested_days:
<<<<<<< HEAD
        # Too many workout days — convert excess to rest
=======
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
        excess = current_workout_count - requested_days
        for i in range(len(days_list) - 1, -1, -1):
            if excess == 0:
                break
            if days_list[i].get("exercises", "-").strip() not in ("-", "", "–"):
                days_list[i].update(rest_template)
                excess -= 1

    elif current_workout_count < requested_days:
<<<<<<< HEAD
        # Too few workout days — convert rest days to "To Be Filled"
=======
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
        needed = requested_days - current_workout_count
        for i in range(len(days_list)):
            if needed == 0:
                break
            if days_list[i].get("exercises", "-").strip() in ("-", "", "–"):
<<<<<<< HEAD
                days_list[i]["focus"]     = "Active Training"
                days_list[i]["warmup"]    = "5 min light cardio; dynamic stretches"
                days_list[i]["exercises"] = "Bodyweight Squat 3x15; Push-Up 3x12; Plank 3x30s"
                days_list[i]["cooldown"]  = "5 min static stretching"
=======
                days_list[i]["focus"] = "Active Training"
                days_list[i]["warmup"] = "5 min light cardio; dynamic stretches"
                days_list[i]["exercises"] = "Bodyweight Squat 3x15; Push-Up 3x12; Plank 3x30s"
                days_list[i]["cooldown"] = "5 min static stretching"
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
                needed -= 1

    data["days"] = days_list
    return data

<<<<<<< HEAD
# =============================================
# JSON EXTRACTION AND TABLE RENDERING
# =============================================

def extract_json(text):
=======

# =============================================
# JSON EXTRACTION AND PROCESSING
# =============================================

def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from text with multiple fallback strategies."""
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    match = re.search(r"(\{.*\"days\"\s*:\s*\[.*\].*\})", text, re.DOTALL)
    if match:
        raw = match.group(1)
        for end in range(len(raw), max(0, len(raw) - 200), -1):
            try:
                return json.loads(raw[:end])
            except json.JSONDecodeError:
                continue

    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    return None


<<<<<<< HEAD
def clean_cell(value):
=======
def clean_cell(value: Any) -> str:
    """Clean a cell value for display."""
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    return str(value).replace("|", "/").replace("\n", "; ").strip()


<<<<<<< HEAD
def render_plan_table(data):
    parts   = []
    summary = data.get("summary", "")
    if summary:
        parts.append(f"**{summary}**")
        parts.append("")

    parts.append("| Day | Focus | Warm-up | Main Exercises | Cool-down |")
    parts.append("|:----|:------|:--------|:---------------|:----------|")

    for d in data.get("days", []):
        day       = clean_cell(d.get("day", ""))
        focus     = clean_cell(d.get("focus", ""))
        warmup    = clean_cell(d.get("warmup",    d.get("warm_up",    d.get("warm-up",    "-"))))
        exercises = clean_cell(d.get("exercises", d.get("main_exercises", d.get("main",   "-"))))
        cooldown  = clean_cell(d.get("cooldown",  d.get("cool_down",  d.get("cool-down",  "-"))))
        parts.append(f"| {day} | {focus} | {warmup} | {exercises} | {cooldown} |")

    notes = data.get("notes", [])
    if notes:
        parts.append("")
        parts.append("### Notes")
        if isinstance(notes, list):
            for n in notes:
                parts.append(f"- {n}")
        else:
            parts.append(str(notes))

    return "\n".join(parts)


def process_plan_response(raw_text: str, requested_days: int) -> str:
    data = extract_json(raw_text)

    if data and "days" in data and len(data["days"]) > 0:
        # Enforce correct day count programmatically
        data     = enforce_workout_days(data, requested_days)
        rendered = render_plan_table(data)
        return rendered

    st.warning("⚠️ Could not parse the plan as JSON. Showing raw output. Try again.")
    return raw_text

# =============================================
# STREAMLIT UI
# =============================================

st.set_page_config(page_title="FitGen AI", layout="wide")
st.title("FitGen AI – Workout Planner")

# RAG STATUS INDICATOR
st.info("💡 Set your preferences in the sidebar and click **Generate Workout Plan** to get started.")



# ---------- Sidebar ----------

with st.sidebar:
    st.header("Preferences")

    days  = st.slider("Days per week", 1, 7, 4)
    hours = st.slider("Hours per session", 0.5, 3.0, 1.0, 0.25)

    goal = st.selectbox(
        "Goal",
        ["general fitness", "muscle gain", "fat loss", "strength", "endurance"],
    )

    level = st.selectbox(
        "Level",
        ["beginner", "intermediate", "advanced"],
    )

    location = st.radio("Location", ["gym", "home"])

    if location == "home":
        equipment = st.text_input("Home equipment", "dumbbells, resistance bands, yoga mat")
    else:
        equipment = "standard gym machines and free weights available"

    injuries = st.text_input("Injuries / limitations", "none")

    generate = st.button("Generate Workout Plan", type="primary")

    # RAG DEBUG PANEL
    st.markdown("---")
    if st.checkbox("🔍 Show RAG Debug"):
        if st.button("Test RAG Retrieval"):
            with st.spinner("Retrieving exercises..."):
                context = build_exercise_context(level, location, equipment, goal)
            st.markdown(f"**Retrieved for: *{goal}* / *{level}* / *{location}***")
            st.text(context)
            st.caption(f"Exercises retrieved: {len([l for l in context.splitlines() if l.startswith('-')])}")

# ---------- Plan generation ----------

if generate:
    exercise_context = build_exercise_context(level, location, equipment, goal)
    prompt = build_plan_prompt(
        days, hours, goal, level, location,
        equipment, injuries, exercise_context,
    )

    with st.status("🤖 Coach is thinking...", expanded=True) as status:
        st.markdown(
            f"**🎯 Goal: {goal.title()} | 📊 Level: {level.title()} | "
            f"📍 {location.title()} | 📅 {days} workout days / {7-days} rest days**"
        )
        st.markdown("**🧠 Generating your personalized plan...**")
        st.markdown("---")

        raw = call_groq_streaming(
            prompt,
            system_prompt=PLAN_SYSTEM_PROMPT,
            status_container=status,
        )

        if raw:
            status.update(label="✅ Plan generated successfully!", state="complete", expanded=False)
        else:
            status.update(label="❌ Generation failed", state="error", expanded=True)

    if raw:
        plan_text = process_plan_response(raw, days)

        st.session_state.messages       = [{"role": "assistant", "content": plan_text}]
        st.session_state.plan_generated = True
        st.session_state.user_context   = {
            "days":      days,
            "hours":     hours,
            "goal":      goal,
            "level":     level,
            "location":  location,
            "equipment": equipment,
            "injuries":  injuries,
            "plan":      plan_text,
        }
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

if user_input := st.chat_input("Ask about your plan..."):
    if not st.session_state.get("plan_generated", False):
        st.warning("Please generate a plan first!")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            ctx = st.session_state.user_context

            followup = textwrap.dedent(f"""
                User profile:
                - Goal: {ctx.get('goal', 'general fitness')}
                - Level: {ctx.get('level', 'beginner')}
                - Location: {ctx.get('location', 'gym')}
                - Equipment: {ctx.get('equipment', 'standard')}
                - Injuries: {ctx.get('injuries', 'none')}
                - Days/week: {ctx.get('days', 4)}, Hours/session: {ctx.get('hours', 1.0)}

                Current plan:
                {ctx.get('plan', 'No plan found.')}

                User question: {user_input}

                Tailor your answer to the user's goal: {ctx.get('goal', 'general fitness')}.
                If updating the plan, output the FULL updated plan as a ```json block.
                Otherwise respond in plain text.
            """).strip()

            message_placeholder = st.empty()
            message_placeholder.markdown("▌")

            raw = call_groq_chat_streaming(
                followup,
                system_prompt=CHAT_SYSTEM_PROMPT,
                message_placeholder=message_placeholder,
            )

            if raw:
                data = extract_json(raw)

                if data and "days" in data and len(data["days"]) > 0:
                    data  = enforce_workout_days(data, ctx.get("days", 4))
                    reply = render_plan_table(data)
                    st.session_state.user_context["plan"] = reply
                    message_placeholder.markdown(reply, unsafe_allow_html=True)
                else:
                    reply = raw
                    message_placeholder.markdown(reply)

                st.session_state.messages.append({"role": "assistant", "content": reply})
=======
def process_plan_data(data: Dict[str, Any], requested_days: int) -> Dict[str, Any]:
    """Process and validate plan data."""
    if data and "days" in data and len(data["days"]) > 0:
        return enforce_workout_days(data, requested_days)
    return data


def get_plan_summary(data: Dict[str, Any]) -> str:
    """Extract plan summary."""
    return data.get("summary", "")


def get_plan_days(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract plan days."""
    return data.get("days", [])


def get_plan_notes(data: Dict[str, Any]) -> List[str]:
    """Extract plan notes."""
    notes = data.get("notes", [])
    if isinstance(notes, str):
        return [notes]
    return notes


# =============================================
# RAG STATUS CHECK
# =============================================

def check_rag_status() -> Tuple[bool, int, str]:
    """
    Check RAG system status.
    Returns: (is_ready, exercise_count, status_message)
    """
    vectorizer, tfidf_matrix, records = setup_rag()
    if vectorizer is None:
        return False, 0, "RAG system not initialized - dataset not found"
    return True, len(records), f"RAG system ready with {len(records)} exercises indexed"


def get_exercise_count_for_query(level: str, location: str, goal: str) -> int:
    """Get the number of exercises matching the query."""
    context = build_exercise_context(level, location, "", goal)
    return len([l for l in context.splitlines() if l.startswith("-")])
>>>>>>> 7a7aaddc568405b897dca5637a2192caadc8ed76
