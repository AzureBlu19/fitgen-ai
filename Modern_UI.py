import os
import re
import json
import time
import uuid
import textwrap
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
groq_client = Groq(api_key=GROQ_API_KEY)

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "megaGymDataset-2.csv")
WEEK_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(
    page_title="FitGen AI",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded",
)

INLINE_CSS = """
<style>
:root {
    --bg: #0f1115;
    --panel: #17191f;
    --panel-2: #1d2028;
    --border: rgba(255,255,255,0.08);
    --text: #eceff4;
    --muted: #9aa4b2;
    --accent: #6d8cff;
}
#MainMenu, header, footer {visibility: hidden;}
.stApp {
    background: var(--bg);
    color: var(--text);
}
.block-container {
    padding-top: 1rem;
    max-width: 1450px;
}
[data-testid="stSidebar"] {
    background: #111318;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
}
.sidebar-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: white;
    margin-bottom: 0.35rem;
}
.sidebar-subtitle {
    color: var(--muted);
    font-size: 0.82rem;
    margin-bottom: 1rem;
}
.chat-section-label {
    font-size: 0.78rem;
    color: var(--muted);
    margin: 0.9rem 0 0.45rem 0;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.main-shell {
    padding: 0.4rem 0 0.9rem 0;
}
.main-title {
    color: white;
    font-size: 1.2rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.main-subtitle {
    color: var(--muted);
    font-size: 0.92rem;
    margin-bottom: 0.9rem;
}
.right-panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.85rem;
    position: sticky;
    top: 1rem;
}
.panel-title {
    color: white;
    font-size: 0.95rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.panel-subtitle {
    color: var(--muted);
    font-size: 0.82rem;
    margin-bottom: 0.9rem;
}
.empty-state {
    border: 1px dashed var(--border);
    border-radius: 14px;
    padding: 2rem 1.2rem;
    text-align: center;
    color: var(--muted);
    background: rgba(255,255,255,0.02);
}
.badge {
    display: inline-block;
    padding: 0.28rem 0.6rem;
    margin: 0 0.35rem 0.35rem 0;
    border-radius: 999px;
    background: rgba(109,140,255,0.12);
    border: 1px solid rgba(109,140,255,0.25);
    color: #dfe7ff;
    font-size: 0.78rem;
}
.stButton > button {
    border-radius: 10px !important;
}
button[kind="primary"] {
    background: var(--accent) !important;
    border: none !important;
}
[data-testid="stChatInput"] {
    padding-top: 0.5rem;
}
[data-testid="stChatMessage"] {
    background: transparent;
}
.stMarkdown table {
    width: 100%;
    border-collapse: collapse;
    border: 1px solid var(--border);
}
.stMarkdown th, .stMarkdown td {
    border-bottom: 1px solid var(--border);
    padding: 0.75rem 0.8rem;
}
.stMarkdown th {
    background: var(--panel-2);
}
</style>
"""
st.markdown(INLINE_CSS, unsafe_allow_html=True)

PLAN_SYSTEM_PROMPT = """
You are a certified fitness coach. You create safe, effective workout plans.
You MUST respond with ONLY a JSON object inside a ```json code fence.
Required JSON structure:
{
  "summary": "Brief 2-3 sentence overview of the plan.",
  "days": [
    {
      "day": "Monday",
      "focus": "Chest and Triceps",
      "warmup": "5 min light cardio; arm circles",
      "exercises": "Bench Press 4x8; Incline DB Press 3x12",
      "cooldown": "5 min stretching"
    }
  ],
  "notes": ["Tip 1", "Tip 2", "Tip 3"]
}
Rules:
- ALWAYS include exactly 7 day objects (Monday through Sunday).
- Separate items with semicolons (;).
- Include sets x reps.
- Output NOTHING before or after the ```json block.
"""

CHAT_SYSTEM_PROMPT = """
You are a certified fitness coach continuing a conversation about a workout plan.
Answer questions helpfully and concisely.
If the user asks to update, change, reschedule, or modify the plan, respond with ONLY the full updated plan as a ```json code block.
Use the exact JSON structure with keys: summary, days, notes.
The days field must be an array of exactly 7 objects, one for each day Monday through Sunday.
Do not wrap the plan inside another object like goal, level, or plan.
Do not include explanations before or after the JSON block when returning an updated plan.
Otherwise respond in plain text.
"""

@dataclass
class UserPreferences:
    days_per_week: int = 4
    hours_per_session: float = 1.0
    goal: str = "general fitness"
    level: str = "beginner"
    location: str = "gym"
    equipment: str = "standard gym machines and free weights available"
    injuries: str = "none"
    preferred_rest_days: str = ""
    preference_notes: str = ""

_gym_df_cache = None
_rag_cache = None
_generation_cache: Dict[str, str] = {}


def load_gym_df() -> pd.DataFrame:
    global _gym_df_cache
    if _gym_df_cache is not None:
        return _gym_df_cache
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    _gym_df_cache = df
    return df


def setup_rag():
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
            documents.append(f"{title} {desc} {bodypart} {equip} {level} {ex_type}")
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
    except Exception:
        return None, None, None


def build_exercise_context(level: str, location: str, equipment_text: str, goal: str) -> str:
    vectorizer, tfidf_matrix, records = setup_rag()
    if vectorizer is None:
        return "- Bodyweight squat\n- Push-ups\n- Plank"
    query = f"{goal} {level} {location} {equipment_text}"
    try:
        query_vec = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1]
        lines = []
        seen = set()
        for idx in top_indices:
            if len(lines) >= 30:
                break
            rec = records[idx]
            title = rec["title"]
            equip = rec["equipment"]
            if level.lower() not in rec["level"].lower():
                continue
            if location == "home":
                home_kw = ["bodyweight", "dumbbell", "kettlebell", "band"]
                if not any(kw in equip.lower() for kw in home_kw):
                    continue
            if title and title not in seen:
                seen.add(title)
                lines.append(f"- {title} ({rec['body_part']}) [{equip}]")
        return "\n".join(lines) if lines else "- Bodyweight movements"
    except Exception:
        return "- Bodyweight movements"


def detect_phase(text: str):
    t = text.lower()
    if len(text) < 10:
        return "Starting...", 5
    elif '"summary"' not in t:
        return "Crafting summary...", 15
    elif '"days"' not in t:
        return "Setting up structure...", 25
    elif t.count('"day"') < 3:
        return "Planning early week...", 40
    elif t.count('"day"') < 5:
        return "Building mid-week...", 60
    elif t.count('"day"') < 7:
        return "Finishing weekend...", 80
    elif '"notes"' not in t:
        return "Adding notes...", 90
    return "Wrapping up...", 100


def call_groq_streaming(prompt: str, system_prompt: str, status_placeholder=None):
    cache_key = hashlib.sha256((system_prompt + prompt).encode()).hexdigest()
    if cache_key in _generation_cache:
        return _generation_cache[cache_key]
    accumulated = ""
    token_count = 0
    start = time.time()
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
                if status_placeholder is not None:
                    elapsed = time.time() - start
                    phase_desc, progress = detect_phase(accumulated)
                    status_placeholder.progress(progress, text=f"{phase_desc} · {elapsed:.1f}s · {token_count} tokens")
        if accumulated:
            _generation_cache[cache_key] = accumulated
            return accumulated
        return ""
    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""


def call_groq_chat_streaming(prompt: str, system_prompt: str, placeholder=None):
    cache_key = hashlib.sha256((system_prompt + prompt).encode()).hexdigest()
    if cache_key in _generation_cache:
        return _generation_cache[cache_key]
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
                if placeholder is not None:
                    placeholder.markdown(accumulated + "▌")
        if placeholder is not None:
            placeholder.markdown(accumulated)
        if accumulated:
            _generation_cache[cache_key] = accumulated
        return accumulated
    except Exception as e:
        st.error(f"❌ {type(e).__name__}: {e}")
        return ""


def build_plan_prompt(prefs: UserPreferences, exercise_context: str) -> str:
    rest_days = 7 - prefs.days_per_week
    rest_pref_line = f"- Preferred rest days: {prefs.preferred_rest_days}" if prefs.preferred_rest_days else ""
    note_line = f"- Additional user preferences from chat: {prefs.preference_notes}" if prefs.preference_notes else ""
    return textwrap.dedent(f"""
    Create a weekly workout plan with these EXACT requirements:
    - Goal: {prefs.goal}
    - ACTIVE workout days: EXACTLY {prefs.days_per_week}
    - REST days: EXACTLY {rest_days}
    - Total days in JSON array: 7 (Monday through Sunday)
    - Max hours per session: {prefs.hours_per_session}
    - Fitness level: {prefs.level}
    - Location: {prefs.location}
    - Equipment: {prefs.equipment}
    - Injuries/limitations: {prefs.injuries}
    {rest_pref_line}
    {note_line}

    Exercises retrieved for this profile — use these:
    {exercise_context}

    Output ONLY a ```json block with 7 day objects.
    Exactly {prefs.days_per_week} days must have real exercises with sets x reps.
    Exactly {rest_days} days must have focus "Rest and Recovery" and exercises "-".
    If preferred rest days are provided, place the rest days on those days.
    Summary must mention the goal: {prefs.goal}.
    """).strip()


def build_chat_prompt(user_input: str, ctx: Dict[str, Any]) -> str:
    return textwrap.dedent(f"""
    User profile:
    - Goal: {ctx.get('goal', 'general fitness')}
    - Level: {ctx.get('level', 'beginner')}
    - Location: {ctx.get('location', 'gym')}
    - Equipment: {ctx.get('equipment', 'standard')}
    - Injuries: {ctx.get('injuries', 'none')}
    - Days/week: {ctx.get('days', 4)}, Hours/session: {ctx.get('hours', 1.0)}
    - Preferred rest days: {ctx.get('preferred_rest_days', '')}
    - Stored chat preferences: {ctx.get('preference_notes', '')}

    Current plan:
    {ctx.get('plan', 'No plan found.')}

    User question: {user_input}

    If updating the plan, output the FULL updated plan as a ```json block using keys summary, days, notes only.
    Otherwise respond in plain text.
    """).strip()


def extract_json(text: str) -> Optional[Dict[str, Any]]:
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
        return None


def normalize_plan_data(data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict):
        return None
    if "days" in data and isinstance(data.get("days"), list):
        return data
    nested_plan = data.get("plan")
    if isinstance(nested_plan, dict):
        days = []
        for day in WEEK_ORDER:
            entry = nested_plan.get(day, {}) if isinstance(nested_plan.get(day, {}), dict) else {}
            days.append({
                "day": day,
                "focus": entry.get("focus", "Rest and Recovery"),
                "warmup": entry.get("warmup", entry.get("warm-up", entry.get("warm_up", "-"))),
                "exercises": entry.get("exercises", entry.get("main_exercises", entry.get("main", "-"))),
                "cooldown": entry.get("cooldown", entry.get("cool-down", entry.get("cool_down", "-"))),
            })
        return {
            "summary": data.get("summary", "Updated workout plan."),
            "days": days,
            "notes": data.get("notes", []),
        }
    return data


def parse_day_mentions(text: str) -> list[str]:
    lowered = text.lower()
    day_names = [d.lower() for d in WEEK_ORDER]
    found = []
    for day in day_names:
        if re.search(rf"\b{day}\b", lowered):
            found.append(day.title())
    range_match = re.search(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b\s*(?:to|through|until|-)\s*\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", lowered)
    if range_match:
        start = range_match.group(1).title()
        end = range_match.group(2).title()
        s = WEEK_ORDER.index(start)
        e = WEEK_ORDER.index(end)
        if s <= e:
            return WEEK_ORDER[s:e+1]
    ordered_found = [d for d in WEEK_ORDER if d in found]
    return ordered_found


def update_chat_preferences_from_text(user_input: str, ctx: Dict[str, Any]):
    lowered = user_input.lower()
    if any(phrase in lowered for phrase in ["rest day", "rest days", "days off"]):
        mentioned_days = parse_day_mentions(user_input)
        if mentioned_days:
            ctx["preferred_rest_days"] = ", ".join(mentioned_days)
            ctx["preference_notes"] = f"Rest days should be {', '.join(mentioned_days)}."


def get_rest_days_from_plan(data: Dict[str, Any]) -> list[str]:
    rest_days = []
    for d in data.get("days", []):
        exercises = str(d.get("exercises", "-")).strip()
        focus = str(d.get("focus", "")).lower()
        if exercises in ("-", "", "–") or "rest" in focus:
            rest_days.append(d.get("day", ""))
    return [d for d in WEEK_ORDER if d in rest_days]


def apply_preferred_rest_days(data: Dict[str, Any], requested_days: int, preferred_rest_days: str) -> Dict[str, Any]:
    preferred = [d.strip() for d in preferred_rest_days.split(",") if d.strip() in WEEK_ORDER]
    expected_rest = 7 - requested_days
    if len(preferred) != expected_rest:
        return data
    rest_template = {
        "focus": "Rest and Recovery",
        "warmup": "-",
        "exercises": "-",
        "cooldown": "Light walking; stretching",
    }
    active_template = {
        "focus": "Active Training",
        "warmup": "5 min light cardio; dynamic stretches",
        "exercises": "Bodyweight Squat 3x15; Push-Up 3x12; Plank 3x30s",
        "cooldown": "5 min static stretching",
    }
    preferred_set = set(preferred)
    for day_data in data.get("days", []):
        if day_data.get("day") in preferred_set:
            day_data.update(rest_template)
        else:
            exercises = str(day_data.get("exercises", "-")).strip()
            if exercises in ("-", "", "–"):
                day_data.update(active_template)
    data["days"] = sorted(data.get("days", []), key=lambda d: WEEK_ORDER.index(d.get("day", "Monday")) if d.get("day", "Monday") in WEEK_ORDER else 99)
    return data


def enforce_workout_days(data: Dict[str, Any], requested_days: int) -> Dict[str, Any]:
    days_list = data.get("days", [])
    if not days_list:
        return data
    order_map = {d: i for i, d in enumerate(WEEK_ORDER)}
    days_list.sort(key=lambda d: order_map.get(d.get("day", ""), 99))
    workout_days = [d for d in days_list if d.get("exercises", "-").strip() not in ("-", "", "–")]
    current = len(workout_days)
    rest_template = {
        "focus": "Rest and Recovery",
        "warmup": "-",
        "exercises": "-",
        "cooldown": "Light walking; stretching",
    }
    if current > requested_days:
        excess = current - requested_days
        for i in range(len(days_list) - 1, -1, -1):
            if excess == 0:
                break
            if days_list[i].get("exercises", "-").strip() not in ("-", "", "–"):
                days_list[i].update(rest_template)
                excess -= 1
    elif current < requested_days:
        needed = requested_days - current
        for i in range(len(days_list)):
            if needed == 0:
                break
            if days_list[i].get("exercises", "-").strip() in ("-", "", "–"):
                days_list[i]["focus"] = "Active Training"
                days_list[i]["warmup"] = "5 min light cardio; dynamic stretches"
                days_list[i]["exercises"] = "Bodyweight Squat 3x15; Push-Up 3x12; Plank 3x30s"
                days_list[i]["cooldown"] = "5 min static stretching"
                needed -= 1
    data["days"] = days_list
    return data


def clean_cell(value):
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    return str(value).replace("|", "/").replace("\n", "; ").strip()


def render_plan_table(data: Dict[str, Any]) -> str:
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


def make_chat(title: Optional[str] = None) -> Dict[str, Any]:
    count = len(st.session_state.get("chats", [])) + 1
    return {
        "id": str(uuid.uuid4()),
        "title": title or f"New Chat {count}",
        "created_at": datetime.now().strftime("%b %d, %H:%M"),
        "messages": [],
        "plan_generated": False,
        "user_context": {},
        "manual_title": False,
    }


def init_state():
    if "chats" not in st.session_state:
        st.session_state.chats = [make_chat("Chat 1")]
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = st.session_state.chats[0]["id"]
    if "chat_search" not in st.session_state:
        st.session_state.chat_search = ""
    if "show_settings_panel" not in st.session_state:
        st.session_state.show_settings_panel = True


def get_active_chat() -> Dict[str, Any]:
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.active_chat_id:
            return chat
    st.session_state.active_chat_id = st.session_state.chats[0]["id"]
    return st.session_state.chats[0]


def add_message(role: str, content: str):
    get_active_chat()["messages"].append({"role": role, "content": content})


def create_new_chat():
    chat = make_chat()
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat["id"]


def clear_active_chat():
    chat = get_active_chat()
    chat["messages"] = []
    chat["plan_generated"] = False
    chat["user_context"] = {}


def delete_chat(chat_id: str):
    if len(st.session_state.chats) == 1:
        st.session_state.chats = [make_chat("Chat 1")]
        st.session_state.active_chat_id = st.session_state.chats[0]["id"]
        return
    st.session_state.chats = [c for c in st.session_state.chats if c["id"] != chat_id]
    if st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = st.session_state.chats[0]["id"]


def auto_title(seed: str):
    chat = get_active_chat()
    if chat.get("manual_title", False):
        return
    if chat["title"].startswith("New Chat") or chat["title"].startswith("Chat "):
        cleaned = re.sub(r"\s+", " ", seed).strip(" .:-")
        cleaned = re.sub(r"^(can you|could you|please|make|create|generate|help me with)\s+", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned)
        if cleaned:
            chat["title"] = cleaned[:40]


def rename_active_chat(new_title: str):
    chat = get_active_chat()
    cleaned = re.sub(r"\s+", " ", new_title).strip()
    if cleaned:
        chat["title"] = cleaned[:40]
        chat["manual_title"] = True


def render_sidebar():
    with st.sidebar:
        active_chat = get_active_chat()
        st.markdown("<div class='sidebar-title'>FitGen AI</div>", unsafe_allow_html=True)
        st.markdown("<div class='sidebar-subtitle'>Saved chats, like ChatGPT.</div>", unsafe_allow_html=True)
        if st.button("✏️  New chat", use_container_width=True):
            create_new_chat()
            st.rerun()

        with st.expander("Current chat", expanded=True):
            rename_value = st.text_input(
                "Rename chat",
                value=active_chat["title"],
                key=f"rename_input_{active_chat['id']}",
                placeholder="Enter chat title"
            )
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Save title", key=f"save_title_{active_chat['id']}", use_container_width=True):
                    rename_active_chat(rename_value)
                    st.rerun()
            with col_b:
                if st.button("Clear current chat", key=f"clear_chat_{active_chat['id']}", use_container_width=True):
                    clear_active_chat()
                    st.rerun()
            st.caption("Chats auto-name themselves until you manually rename them.")

        st.session_state.chat_search = st.text_input("Search chats", value=st.session_state.chat_search, placeholder="Search chats")
        st.markdown("<div class='chat-section-label'>Your chats</div>", unsafe_allow_html=True)
        query = st.session_state.chat_search.strip().lower()
        filtered = []
        for chat in st.session_state.chats:
            if not query or query in chat["title"].lower():
                filtered.append(chat)
        if not filtered:
            st.caption("No chats found.")
        for chat in filtered:
            col1, col2 = st.columns([5, 1])
            prefix = "● " if chat["id"] == st.session_state.active_chat_id else ""
            with col1:
                if st.button(prefix + chat["title"], key=f"open_{chat['id']}", use_container_width=True):
                    st.session_state.active_chat_id = chat["id"]
                    st.rerun()
            with col2:
                if st.button("×", key=f"del_{chat['id']}", use_container_width=True):
                    delete_chat(chat["id"])
                    st.rerun()


def render_right_panel(active_chat: Dict[str, Any]):
    ctx = active_chat.get("user_context", {})
    st.markdown("<div class='right-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Workout setup</div>", unsafe_allow_html=True)
    with st.expander("Plan settings", expanded=True):
        days = st.slider("Days per week", 1, 7, ctx.get("days", 4))
        hours = st.slider("Hours per session", 0.5, 3.0, float(ctx.get("hours", 1.0)), 0.25)
        goals = ["general fitness", "muscle gain", "fat loss", "strength", "endurance"]
        levels = ["beginner", "intermediate", "advanced"]
        goal = st.selectbox("Goal", goals, index=goals.index(ctx.get("goal", "general fitness")))
        level = st.selectbox("Level", levels, index=levels.index(ctx.get("level", "beginner")))
        location = st.radio("Location", ["gym", "home"], index=0 if ctx.get("location", "gym") == "gym" else 1, horizontal=True)
        if ctx.get("preferred_rest_days"):
            st.caption(f"Remembered rest days: {ctx.get('preferred_rest_days')}")
        if location == "home":
            equipment = st.text_input("Home equipment", ctx.get("equipment", "dumbbells, resistance bands, yoga mat"))
        else:
            equipment = "standard gym machines and free weights available"
            st.text_input("Gym equipment", equipment, disabled=True)
        injuries = st.text_input("Injuries / limitations", ctx.get("injuries", "none"))
    with st.expander("Retrieved exercise context", expanded=False):
        st.text(build_exercise_context(
            ctx.get("level", "beginner"),
            ctx.get("location", "gym"),
            ctx.get("equipment", "standard gym machines and free weights available"),
            ctx.get("goal", "general fitness"),
        ))
    generate = st.button("Generate workout", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    prefs = UserPreferences(
        days_per_week=days,
        hours_per_session=hours,
        goal=goal,
        level=level,
        location=location,
        equipment=equipment,
        injuries=injuries,
        preferred_rest_days=ctx.get("preferred_rest_days", ""),
        preference_notes=ctx.get("preference_notes", ""),
    )
    return prefs, generate


def main():
    init_state()
    render_sidebar()
    active_chat = get_active_chat()

    toggle_left, toggle_right = st.columns([5, 1])
    with toggle_right:
        toggle_label = "Hide settings" if st.session_state.show_settings_panel else "Show settings"
        if st.button(toggle_label, use_container_width=True):
            st.session_state.show_settings_panel = not st.session_state.show_settings_panel
            st.rerun()

    if st.session_state.show_settings_panel:
        left, right = st.columns([2.9, 0.95], gap="large")
    else:
        left = st.container()
        right = None

    with left:
        st.markdown("<div class='main-shell'>", unsafe_allow_html=True)
        st.markdown("<div class='main-title'>FitGen AI</div>", unsafe_allow_html=True)
        st.markdown("<div class='main-subtitle'>Minimal chat-first layout with saved conversations.</div>", unsafe_allow_html=True)

        ctx = active_chat.get("user_context", {})
        if ctx:
            st.markdown(
                f"<span class='badge'>Goal: {ctx.get('goal', 'n/a')}</span>"
                f"<span class='badge'>Level: {ctx.get('level', 'n/a')}</span>"
                f"<span class='badge'>Location: {ctx.get('location', 'n/a')}</span>"
                f"<span class='badge'>Days: {ctx.get('days', '-')}</span>",
                unsafe_allow_html=True,
            )

        if not active_chat["messages"]:
            st.markdown(
                """
                <div class='empty-state'>
                    <h3 style='margin-bottom:0.45rem; color:white;'>Start a new workout chat</h3>
                    <div>Use the left sidebar for chat history and the right panel to generate or update a plan.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for msg in active_chat["messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"], unsafe_allow_html=True)

        user_input = st.chat_input("Ask about your workout plan...")
        st.markdown("</div>", unsafe_allow_html=True)

    if right is not None:
        with right:
            prefs, generate = render_right_panel(active_chat)
    else:
        ctx = active_chat.get("user_context", {})
        prefs = UserPreferences(
            days_per_week=ctx.get("days", 4),
            hours_per_session=float(ctx.get("hours", 1.0)),
            goal=ctx.get("goal", "general fitness"),
            level=ctx.get("level", "beginner"),
            location=ctx.get("location", "gym"),
            equipment=ctx.get("equipment", "standard gym machines and free weights available"),
            injuries=ctx.get("injuries", "none"),
        )
        generate = False

    if generate:
        with left:
            status_placeholder = st.empty()
        exercise_context = build_exercise_context(prefs.level, prefs.location, prefs.equipment, prefs.goal)
        prompt = build_plan_prompt(prefs, exercise_context)
        raw = call_groq_streaming(prompt, PLAN_SYSTEM_PROMPT, status_placeholder)
        status_placeholder.empty()
        if raw:
            data = normalize_plan_data(extract_json(raw))
            if data and "days" in data:
                data = enforce_workout_days(data, prefs.days_per_week)
                data = apply_preferred_rest_days(data, prefs.days_per_week, prefs.preferred_rest_days)
                plan_text = render_plan_table(data)
                remembered_rest_days = ", ".join(get_rest_days_from_plan(data))
            else:
                plan_text = raw
                remembered_rest_days = prefs.preferred_rest_days
            active_chat = get_active_chat()
            active_chat["messages"].append({"role": "assistant", "content": plan_text})
            active_chat["plan_generated"] = True
            active_chat["user_context"] = {
                **active_chat.get("user_context", {}),
                "days": prefs.days_per_week,
                "hours": prefs.hours_per_session,
                "goal": prefs.goal,
                "level": prefs.level,
                "location": prefs.location,
                "equipment": prefs.equipment,
                "injuries": prefs.injuries,
                "preferred_rest_days": remembered_rest_days,
                "plan": plan_text,
            }
            auto_title(f"{prefs.goal.title()} plan")
            st.rerun()

    if user_input:
        active_chat = get_active_chat()
        add_message("user", user_input)
        auto_title(user_input)
        active_chat.setdefault("user_context", {})
        update_chat_preferences_from_text(user_input, active_chat["user_context"])
        if not active_chat.get("plan_generated", False):
            add_message("assistant", "Please generate a workout plan first using the panel on the right.")
            st.rerun()
        with left:
            with st.chat_message("assistant"):
                placeholder = st.empty()
                raw = call_groq_chat_streaming(build_chat_prompt(user_input, active_chat["user_context"]), CHAT_SYSTEM_PROMPT, placeholder)
        if raw:
            data = normalize_plan_data(extract_json(raw))
            if data and "days" in data:
                data = enforce_workout_days(data, active_chat["user_context"].get("days", 4))
                data = apply_preferred_rest_days(data, active_chat["user_context"].get("days", 4), active_chat["user_context"].get("preferred_rest_days", ""))
                reply = render_plan_table(data)
                active_chat["user_context"]["plan"] = reply
                active_chat["user_context"]["preferred_rest_days"] = ", ".join(get_rest_days_from_plan(data))
            else:
                reply = raw
            add_message("assistant", reply)
        st.rerun()


if __name__ == "__main__":
    main()
