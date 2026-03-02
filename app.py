import os
import textwrap
import re
import json
import time
import hashlib
import pandas as pd
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

# =============================================
# CONFIGURATION
# =============================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

groq_client = Groq(api_key=GROQ_API_KEY)

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "megaGymDataset-2.csv")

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

# =============================================
# THINKING PHASE DETECTION
# =============================================

def detect_phase(accumulated_text: str) -> str:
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
# GROQ STREAMING — PLAN GENERATION
# =============================================

def call_groq_streaming(prompt, system_prompt, status_container=None):
    cache_key = hashlib.sha256((system_prompt + prompt).encode("utf-8")).hexdigest()
    if cache_key in st.session_state.generation_cache:
        return st.session_state.generation_cache[cache_key]

    accumulated = ""
    token_count = 0
    start_time = time.time()

    if status_container:
        phase_text = status_container.empty()
        stats_text = status_container.empty()
        code_block = status_container.empty()

    try:
        stream = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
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

                if status_container:
                    elapsed = time.time() - start_time
                    speed = token_count / elapsed if elapsed > 0 else 0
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
            speed = token_count / elapsed if elapsed > 0 else 0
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

    try:
        response = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=8192,
            temperature=0.7,
        )
        text = response.choices[0].message.content
        if text:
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

    accumulated = ""

    try:
        stream = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            stream=True,
            max_tokens=8192,
            temperature=0.7,
        )

        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                accumulated += token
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
# PROMPT BUILDER
# =============================================

def build_exercise_context(level, location, equipment_text):
    """Filter the exercise dataset and return a diverse text list for the prompt."""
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
            and equipment_text.lower() != "standard gym machines and free weights available"
        ):
            words = [w.strip() for w in equipment_text.split(",") if w.strip()]
            if words:
                pattern = "|".join(words)
                df = df[df["Equipment"].str.contains(pattern, case=False, na=False)]

    # Sample up to 3 exercises per body part for diversity
    if "BodyPart" in df.columns and not df.empty:
        df = (
            df.groupby("BodyPart", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), 3), random_state=42))
        )

    # Build exercise lines
    lines = []
    for _, row in df.iterrows():
        title = str(row.get("Title", "")).replace("|", "/")
        body_part = str(row.get("BodyPart", "")).replace("|", "/")
        equip = str(row.get("Equipment", "")).replace("|", "/")
        lines.append(f"- {title} ({body_part}) [{equip}]")

    return "\n".join(lines) if lines else "- Bodyweight movements"


def build_plan_prompt(days, hours, goal, level, location, equipment, injuries, exercise_context):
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

    days = st.slider("Days per week", 1, 7, 4)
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

# =============================================
# JSON EXTRACTION AND TABLE RENDERING
# =============================================

def extract_json(text):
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
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    return str(value).replace("|", "/").replace("\n", "; ").strip()


def render_plan_table(data):
    parts = []

    summary = data.get("summary", "")
    if summary:
        parts.append(f"**{summary}**")
        parts.append("")

    parts.append("| Day | Focus | Warm-up | Main Exercises | Cool-down |")
    parts.append("|:----|:------|:--------|:---------------|:----------|")

    for d in data.get("days", []):
        day = clean_cell(d.get("day", ""))
        focus = clean_cell(d.get("focus", ""))
        warmup = clean_cell(d.get("warmup", d.get("warm_up", d.get("warm-up", "-"))))
        exercises = clean_cell(d.get("exercises", d.get("main_exercises", d.get("main", "-"))))
        cooldown = clean_cell(d.get("cooldown", d.get("cool_down", d.get("cool-down", "-"))))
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


def process_plan_response(raw_text):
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

if generate:
    exercise_context = build_exercise_context(level, location, equipment)
    prompt = build_plan_prompt(
        days, hours, goal, level, location,
        equipment, injuries, exercise_context,
    )

    with st.status("🤖 Coach is thinking...", expanded=True) as status:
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
        plan_text = process_plan_response(raw)

        st.session_state.messages = [{"role": "assistant", "content": plan_text}]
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
    if not st.session_state.get("plan_generated", False):
        st.warning("Please generate a plan first!")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            ctx = st.session_state.user_context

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

            raw = call_groq_chat_streaming(
                followup,
                system_prompt=CHAT_SYSTEM_PROMPT,
                message_placeholder=message_placeholder,
            )

            if raw:
                data = extract_json(raw)

                if data and "days" in data and len(data["days"]) > 0:
                    reply = render_plan_table(data)
                    st.session_state.user_context["plan"] = reply
                    message_placeholder.markdown(reply, unsafe_allow_html=True)
                else:
                    reply = raw
                    message_placeholder.markdown(reply)

                st.session_state.messages.append({"role": "assistant", "content": reply})
