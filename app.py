import os
import textwrap
import re
import json
import time
import hashlib
import requests
import pandas as pd
import streamlit as st
from dotenv import load_dotenv


# =============================================
#  CONFIGURATION
# =============================================

load_dotenv()

OLLAMA_BASE = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE}/api/tags"
MODEL_NAME = os.getenv("OLLAMA_MODEL", "gemma3:12b")

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "megaGymDataset.csv")


# =============================================
#  DATA LOADING
# =============================================


@st.cache_data
def load_gym_df(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


# =============================================
#  SESSION STATE INITIALIZATION
# =============================================

if "generation_cache" not in st.session_state:
    st.session_state.generation_cache = {}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "plan_generated" not in st.session_state:
    st.session_state.plan_generated = False
if "user_context" not in st.session_state:
    st.session_state.user_context = {}


# =============================================
#  SYSTEM PROMPTS
# =============================================

PLAN_SYSTEM_PROMPT = """
You are a certified fitness coach. You create safe, effective workout plans.

You MUST respond with ONLY a JSON object inside a ```json code fence.
Do NOT write Markdown tables.
Do NOT write any text before or after the ```json block.

Required JSON structure:

```json
{
  "summary": "Brief 2-3 sentence overview of the plan.",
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
Mark rest days with focus "Rest and Recovery" and exercises "-".
Separate multiple items with semicolons (;).
Always include sets x reps for exercises (e.g. "Squat 4x8").
The "notes" array should have 3-5 practical tips.
Output NOTHING before or after the ```json block.
"""
CHAT_SYSTEM_PROMPT = """
You are a certified fitness coach continuing a conversation about a workout plan.
Answer questions helpfully and concisely.
If the user asks you to UPDATE or CHANGE the plan, output the full updated plan
as a ```json code block using the exact same JSON structure with keys:
summary, days (array of 7 objects with day/focus/warmup/exercises/cooldown), notes.
Otherwise just respond in plain text.
"""

# ---------- Helpers ----------


def check_ollama_ready():
    """Check if Ollama is running and the model is available."""
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=5)
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        return False, (
            "Ollama is not running.\n\n"
            "Start it with:\n\nollama serve\n"
        )
    except Exception as e:
        return False, f"Cannot reach Ollama at {OLLAMA_BASE}: {e}"

    try:
        models = r.json().get("models", [])
        available = [m.get("name", "") for m in models]
        
        if not any(MODEL_NAME in name for name in available):
            nice = ", ".join(available) if available else "(none)"
            return False, (
                f"**Model `{MODEL_NAME}` not found.**\n\n"
                f"Available models: {nice}\n\n"
                f"Pull it with:\n```\nollama pull {MODEL_NAME}\n```"
            )
    except Exception as e:
        return False, f"Could not parse model list: {e}"

    return True, "OK"

# =============================================
# THINKING PHASE DETECTION
# =============================================

def detect_phase(accumulated_text: str) -> str:
    """
    Look at what the model has written so far and return
    a human-readable phase label for the status display.
    """
    text = accumulated_text.lower()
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
# STREAMING OLLAMA CALL (THE KEY NEW FEATURE)
# =============================================

def call_ollama_streaming(prompt, system_prompt, status_container=None):
    """
    Send a prompt to Ollama with streaming enabled.
    Shows live token output inside the status_container.
    Returns the complete response text.
    """
    # Create a unique key for caching based on prompts
    cache_key = hashlib.sha256(
        (system_prompt + prompt).encode("utf-8")
    ).hexdigest()

    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]

    # Pre-flight check
    ready, msg = check_ollama_ready()
    if not ready:
        st.error(msg)
        return ""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "options": {
            "num_predict": 16384,
            "temperature": 0.7,
        },
    }

    try:
        resp = requests.post(
            OLLAMA_CHAT_URL,
            json=payload,
            timeout=600,
            stream=True,
        )
        resp.raise_for_status()

        accumulated = ""
        token_count = 0
        start_time = time.time()

        if status_container:
            phase_text = status_container.empty()
            stats_text = status_container.empty()
            code_block = status_container.empty()

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Handle different Ollama API response formats
            token = chunk.get("message", {}).get("content", "")
            if not token:
                token = chunk.get("response", "")

            if token:
                accumulated += token
                token_count += 1

                if status_container:
                    elapsed = time.time() - start_time
                    speed = token_count / elapsed if elapsed > 0 else 0

                    # Custom phase detection (assumes detect_phase exists)
                    phase = detect_phase(accumulated)
                    phase_text.markdown(f"**{phase}**")

                    stats_text.caption(
                        f"⏱️ {elapsed:.1f}s elapsed  •  "
                        f"📊 {token_count} tokens  •  "
                        f"⚡ {speed:.1f} tokens/sec"
                    )

                    # Scrolling display window for long outputs
                    display_text = accumulated
                    if len(display_text) > 3000:
                        display_text = (
                            "... (earlier output hidden) ...\n\n"
                            + display_text[-3000:]
                        )
                    code_block.code(display_text, language="json")

            if chunk.get("done", False):
                if chunk.get("done_reason") == "length":
                    st.warning(
                        "⚠️ Response was **truncated** (token limit). "
                        "The plan may be incomplete."
                    )
                break

        # Final UI update
        if status_container:
            elapsed = time.time() - start_time
            speed = token_count / elapsed if elapsed > 0 else 0
            phase_text.markdown("**✅ Generation complete!**")
            stats_text.caption(
                f"⏱️ {elapsed:.1f}s total  •  "
                f"📊 {token_count} tokens  •  "
                f"⚡ {speed:.1f} tokens/sec"
            )

        if accumulated:
            st.session_state.generation_cache[cache_key] = accumulated
            return accumulated

        st.warning("⚠️ Ollama returned an empty response.")
        return ""

    except requests.exceptions.Timeout:
        st.error("⏰ Timeout — the model took longer than 600 seconds.")
    except requests.exceptions.ConnectionError:
        st.error("❌ Connection lost. Is `ollama serve` still running?")
    except requests.exceptions.HTTPError:
        st.error(f"❌ HTTP {resp.status_code}: {resp.text}")
    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")

    return ""

# =============================================
# NON-STREAMING FALLBACK (for follow-up chat)
# =============================================# 


def call_ollama_simple(prompt: str, system_prompt: str) -> str:
    """Non-streaming call for short follow-up responses."""
    # Check cache first
    cache_key = hashlib.sha256(
        (system_prompt + prompt).encode("utf-8")
    ).hexdigest()
    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]

    # Pre-flight check
    ready, msg = check_ollama_ready()
    if not ready:
        st.error(msg)
        return ""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "num_predict": 16384,
            "temperature": 0.7,
        },
    }

    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=600)
        resp.raise_for_status()
        j = resp.json()

        text = j.get("message", {}).get("content", "")
        if not text:
            text = j.get("response", "")

        if text:
            st.session_state.generation_cache[cache_key] = text
            return text

        return ""

    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""


# =============================================
# STREAMING FOLLOW-UP (for chat responses)
# =============================================

def call_ollama_chat_streaming(prompt: str, system_prompt: str, message_placeholder) -> str:
    """
    Stream a follow-up chat response directly into a
    Streamlit message placeholder, token by token.
    """
    # Check cache first
    cache_key = hashlib.sha256(
        (system_prompt + prompt).encode("utf-8")
    ).hexdigest()
    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]

    # Pre-flight check
    ready, msg = check_ollama_ready()
    if not ready:
        st.error(msg)
        return ""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "options": {
            "num_predict": 16384,
            "temperature": 0.7,
        },
    }

    try:
        resp = requests.post(
            OLLAMA_CHAT_URL,
            json=payload,
            timeout=600,
            stream=True,
        )
        resp.raise_for_status()

        accumulated = ""

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            token = chunk.get("message", {}).get("content", "")
            if token:
                accumulated += token
                # Show text as it streams in
                message_placeholder.markdown(accumulated + "▌")

            if chunk.get("done", False):
                break

        # Remove cursor and show final text
        if accumulated:
            message_placeholder.markdown(accumulated)
            st.session_state.generation_cache[cache_key] = accumulated
            return accumulated

        return ""

    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""

# =============================================
# PROMPT BUILDER
# =============================================

def build_exercise_context(level, location, equipment_text):
    """Filter the exercise dataset and return a text list for the prompt."""
    df = load_gym_df().copy()
    if df.empty:
        return (
            "- Bodyweight squat (Legs)\n"
            "- Push-ups (Chest)\n"
            "- Plank (Core)"
        )

    # Filter by level
    if "Level" in df.columns:
        df = df[df["Level"].str.contains(level, case=False, na=False)]

    # Filter by equipment
    if "Equipment" in df.columns:
        if location == "home":
            home_kw = ["bodyweight", "dumbbell", "kettlebell", "band"]
            pattern = "|".join(home_kw)
            df = df[df["Equipment"].str.contains(pattern, case=False, na=False)]
        elif (
            equipment_text
            and equipment_text.lower()
            != "standard gym machines and free weights available"
        ):
            words = [w.strip() for w in equipment_text.split(",") if w.strip()]
            if words:
                pattern = "|".join(words)
                df = df[df["Equipment"].str.contains(pattern, case=False, na=False)]

    # Limit results
    df = df.head(15)

    # Build exercise lines
    lines = []
    for _, row in df.iterrows():
        title = str(row.get("Title", "")).replace("|", "/")
        body_part = str(row.get("BodyPart", "")).replace("|", "/")
        equip = str(row.get("Equipment", "")).replace("|", "/")
        lines.append(f"- {title} ({body_part}) [{equip}]")

    return "\n".join(lines) if lines else "- Bodyweight movements"

def build_plan_prompt(
    days, hours, goal, level, location, equipment, injuries, exercise_context
):
    """Build a structured prompt for generating a workout plan."""
    return textwrap.dedent(f"""
        Create a weekly workout routine:
        - Days per week: {days}
        - Max hours per session: {hours}
        - Goal: {goal}
        - Level: {level}
        - Location: {location}
        - Equipment: {equipment}
        - Injuries or limitations: {injuries}

        Available exercises (use these when possible):
        {exercise_context}

        Respond with ONLY a ```json block.
        Include all 7 days (Monday through Sunday) and sets x reps.
    """).strip()

# =============================================
# STREAMLIT UI
# =============================================

st.set_page_config(page_title="FitGen AI", layout="wide")
st.title("FitGen AI – Workout Planner")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "plan_generated" not in st.session_state:
    st.session_state.plan_generated = False
if "user_context" not in st.session_state:
    st.session_state.user_context = {}

# ---------- Sidebar ----------

with st.sidebar:
    st.header("Preferences")

    # Days and hours
    days = st.slider("Days per week", 1, 7, 4)
    hours = st.slider("Hours per session", 0.5, 3.0, 1.0, 0.25)

    # Goal selection
    goal = st.selectbox(
        "Goal",
        [
            "general fitness",
            "muscle gain",
            "fat loss",
            "strength",
            "endurance",
        ],
    )

    # Level selection
    level = st.selectbox(
        "Level",
        [
            "beginner",
            "intermediate",
            "advanced",
        ],
    )

    # Location and equipment
    location = st.radio("Location", ["gym", "home"])

    if location == "home":
        equipment = st.text_input(
            "Home equipment",
            "dumbbells, resistance bands, yoga mat",
        )
    else:
        equipment = "standard gym machines and free weights available"

    # Injuries or limitations
    injuries = st.text_input("Injuries / limitations", "none")

    # Generate button
    generate = st.button("Generate Workout Plan", type="primary")

# ──────────────────────────────────────────────
#  JSON EXTRACTION AND TABLE RENDERING
# ──────────────────────────────────────────────

def extract_json(text):
    """
    Extract a JSON object from the model response.
    Tries three strategies in order:
    1. Parse from json ... code fence
    2. Find outermost { ... } containing "days"
    3. Parse the entire text as raw JSON
    """

    # Strategy 1: code fence
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 2: find { ... } containing "days"
    match = re.search(r"(\{.*\"days\"\s*:\s*\[.*\].*\})", text, re.DOTALL)
    if match:
        raw = match.group(1)
        # Try trimming from the end in case of trailing junk
        for end in range(len(raw), max(0, len(raw) - 200), -1):
            try:
                return json.loads(raw[:end])
            except json.JSONDecodeError:
                continue

    # Strategy 3: entire text is JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    return None


def clean_cell(value):
    """Normalise any cell value into a clean single-line string."""
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    return str(value).replace("|", "/").replace("\n", "; ").strip()


def render_plan_table(data):
    """Build a complete Markdown table from a parsed JSON plan."""
    parts = []

    # Summary
    summary = data.get("summary", "")
    if summary:
        parts.append(f"**{summary}**")
        parts.append("")

    # Table header
    parts.append("| Day | Focus | Warm-up | Main Exercises | Cool-down |")
    parts.append("|:----|:------|:--------|:---------------|:----------|")

    # Table rows — built in Python so they never break
    for d in data.get("days", []):
        day = clean_cell(d.get("day", ""))
        focus = clean_cell(d.get("focus", ""))

        warmup = clean_cell(
            d.get("warmup",
            d.get("warm_up",
            d.get("warm-up", "-")))
        )

        exercises = clean_cell(
            d.get("exercises",
            d.get("main_exercises",
            d.get("main", "-")))
        )

        cooldown = clean_cell(
            d.get("cooldown",
            d.get("cool_down",
            d.get("cool-down", "-")))
        )

        parts.append(
            f"| {day} | {focus} | {warmup} | {exercises} | {cooldown} |"
        )

    # Notes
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


def process_plan_response(raw_text):
    """
    Take raw model output, extract JSON, render as a Markdown table.
    Falls back to raw text if JSON parsing fails.
    """
    data = extract_json(raw_text)

    if data and "days" in data and len(data["days"]) > 0:
        rendered = render_plan_table(data)
        day_count = len(data["days"])
        if day_count < 7:
            rendered += (
                f"\n\n⚠️ *Only {day_count} out of 7 days were returned. "
                f"Click **Generate Workout Plan** again for a complete plan.*"
            )
        return rendered

    st.warning(
        "⚠️ Could not parse the plan as JSON. "
        "Showing raw model output. Try generating again."
    )
    return raw_text


# ---------- Plan generation ----------


# Build exercise context and prompt
if generate:
    exercise_context = build_exercise_context(level, location, equipment)
    prompt = build_plan_prompt(
        days, hours, goal, level, location,
        equipment, injuries, exercise_context,
    )
    
    with st.status(
        "🤖 Coach is thinking...",
        expanded=True,
    ) as status:

        st.markdown("**🔍 Analyzing your preferences...**")
        time.sleep(0.5)

        st.markdown("**📚 Selecting exercises from database...**")
        time.sleep(0.3)

        st.markdown("**🧠 Generating your personalized plan...**")
        st.markdown("---")

        raw = call_ollama_streaming(
            prompt,
            system_prompt=PLAN_SYSTEM_PROMPT,
            status_container=status,
        )

        if raw:
            status.update(
                label="✅ Plan generated successfully!",
                state="complete",
                expanded=False,
            )
        else:
            status.update(
                label="❌ Generation failed",
                state="error",
                expanded=True,
            )

    # Process and save the plan if generation was successful
    if raw:
        plan_text = process_plan_response(raw)

        st.session_state.messages = [
            {"role": "assistant", "content": plan_text}
        ]
        st.session_state.plan_generated = True
        st.session_state.user_context = {
            "days": days,
            "hours": hours,
            "goal": goal,
            "level": level,
            "location": location,
            "equipment": equipment,
            "injuries": injuries,
            "plan": plan_text,
        }
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

if user_input := st.chat_input("Ask about your plan..."):
    # 1. Validation Check
    if not st.session_state.get("plan_generated", False):
        st.warning("Please generate a plan first!")
    else:
        # 2. Append User Message to State and Display
        st.session_state.messages.append({
            "role": "user", 
            "content": user_input
        })
        
        with st.chat_message("user"):
            st.markdown(user_input)

        # 3. Assistant Logic
        with st.chat_message("assistant"):
            ctx = st.session_state.user_context
            
            # Prepare context-aware prompt for the LLM
            followup = textwrap.dedent(f"""
                User context: {ctx}

                Current plan:
                {ctx.get('plan', 'No plan found.')}

                User question: {user_input}

                If updating the plan, output the FULL updated plan
                as a ```json block with the same structure.
                Otherwise respond in plain text.
            """).strip()

            message_placeholder = st.empty()
            message_placeholder.markdown("▌")

            # Call the streaming function (assumes this is defined elsewhere)
            raw = call_ollama_chat_streaming(
                followup,
                system_prompt=CHAT_SYSTEM_PROMPT,
                message_placeholder=message_placeholder,
            )

            # 4. Post-processing Response
            if raw:
                # Attempt to extract JSON if the model provided an update
                data = extract_json(raw)
                
                if data and "days" in data and len(data["days"]) > 0:
                    # Render the new plan as a table/formatted string
                    reply = render_plan_table(data)
                    st.session_state.user_context["plan"] = reply
                    message_placeholder.markdown(
                        reply, 
                        unsafe_allow_html=True
                    )
                else:
                    # Regular text response
                    reply = raw
                    message_placeholder.markdown(reply)

                # Save the assistant response to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reply,
                })