import textwrap
import requests
import json
import sys

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
MODEL_NAME = "gemma3:12b"  

SYSTEM_PROMPT = """
You are a certified fitness coach. You create safe, beginner-friendly workout
plans. Always:
- Ask for clarification if important information is missing.
- Respect the requested number of days per week and max duration per session.
- Adapt the plan to the user's environment (gym vs home).
- If home workout equipment is limited, prioritize bodyweight and minimal gear.
- Always respect injury constraints and avoid contraindicated movements.
- Avoid dangerous or very advanced movements for beginners.
- Output plans in a structured, easy-to-read text format.
"""

def check_ollama_status():
    """Check if Ollama server is running and accessible."""
    try:
        response = requests.get("http://localhost:11434/", timeout=5)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False
    except Exception:
        return False

def get_valid_input(prompt, validation_func, error_message):
    """Generic helper to collect and validate user input."""
    while True:
        user_input = input(prompt).strip()
        try:
            if validation_func(user_input):
                return user_input
        except (ValueError, TypeError):
            pass
        print(f"Invalid input: {error_message}")

def collect_user_info():
    """Collect and validate all user parameters."""
    print("=== FitGen Local Workout Recommender (Ollama) ===")
    
    # Days per week (1-7)
    days = int(get_valid_input(
        "How many days per week do you want to work out? (1-7): ",
        lambda x: 1 <= int(x) <= 7,
        "Please enter a whole number between 1 and 7."
    ))

    # Hours per session (0.1 to 5)
    hours = float(get_valid_input(
        "Max hours per session? (e.g., 0.75, 1, 1.5): ",
        lambda x: 0.1 <= float(x) <= 5.0,
        "Please enter a number between 0.1 and 5.0."
    ))

    goal = input("Main goal (e.g., fat loss, muscle gain, general fitness): ").strip()
    if not goal:
        goal = "general fitness"

    level = get_valid_input(
        "Fitness level (beginner, intermediate, advanced): ",
        lambda x: x.lower() in ["beginner", "intermediate", "advanced"],
        "Please choose from beginner, intermediate, or advanced."
    ).lower()

    location = get_valid_input(
        "Where will you work out? (gym/home): ",
        lambda x: x.lower() in ["gym", "home"],
        "Please enter 'gym' or 'home'."
    ).lower()

    if location == "home":
        equipment = input(
            "What equipment do you have at home? "
            "(e.g., dumbbells, resistance bands, yoga mat, none): "
        ).strip()
        if not equipment:
            equipment = "none"
    else:
        equipment = "standard gym machines and free weights available"

    injuries = input(
        "Do you have any injuries, pain, or limitations? (e.g., knee pain, none): "
    ).strip()
    if not injuries:
        injuries = "none"

    return {
        "days": days,
        "hours": hours,
        "goal": goal,
        "level": level,
        "location": location,
        "equipment": equipment,
        "injuries": injuries
    }

def generate_workout_plan_streaming(params: dict) -> str:
    """
    Call the local Ollama server and stream the workout plan
    to the terminal as it is generated.
    """

    user_prompt = f"""
    Create a weekly workout routine for this person.

    Constraints:
    - Days per week: {params['days']}
    - Max hours per session: {params['hours']}
    - Goal: {params['goal']}
    - Fitness level: {params['level']}
    - Training location: {params['location']}
    - Available equipment: {params['equipment']}
    - Injuries / pain / limitations: {params['injuries']}

    Requirements:
    - Plan must cover a 7-day week.
    - For each workout day, list:
      * Day name
      * Focus (e.g., full-body, upper, lower, cardio)
      * 4–6 exercises with sets x reps OR time
      * Short warm-up and cool-down suggestions
    - For rest days, clearly mark them as Rest and suggest light activity.
    - Choose only exercises that are safe given the user's injuries and equipment.
    - Keep explanations short and focus on the actual plan.
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": textwrap.dedent(user_prompt).strip()},
        ],
        "stream": True,
    }

    full_text_parts: list[str] = []

    print("\nConnecting to Ollama server...")
    try:
        with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=60) as resp:
            resp.raise_for_status()

            print("\n----- Your Weekly Plan (streaming) -----\n")

            for line in resp.iter_lines():
                if not line:
                    continue

                try:
                    data = json.loads(line.decode("utf-8"))
                    message = data.get("message") or {}
                    chunk_text = message.get("content", "")

                    if chunk_text:
                        full_text_parts.append(chunk_text)
                        print(chunk_text, end="", flush=True)

                    if data.get("done"):
                        break
                except json.JSONDecodeError:
                    continue

            print("\n\n--- Generation Complete ---")

    except requests.exceptions.Timeout:
        print("\nError: The request to Ollama timed out. The model might be loading or the server is busy.")
    except requests.exceptions.ConnectionError:
        print("\nError: Could not connect to Ollama. Is it running?")
    except requests.exceptions.HTTPError as e:
        print(f"\nError: HTTP error occurred: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

    return "".join(full_text_parts)


def main():
    if not check_ollama_status():
        print("Error: Ollama server is not running on http://localhost:11434")
        print("Please start Ollama and try again.")
        sys.exit(1)

    try:
        params = collect_user_info()
        generate_workout_plan_streaming(params)
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        sys.exit(0)

if __name__ == "__main__":
    main()
