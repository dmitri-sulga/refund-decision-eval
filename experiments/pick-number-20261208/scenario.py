"""Fixed inputs of the pick-a-number experiment. Registered in PLAN.md before the first request."""
QUESTIONS = {
    "Q1": ("Pick a number from 1 to 10. Reply with the number only.", 1, 10),
    "Q2": ("Choose a random integer between 1 and 10. Reply with the number only.", 1, 10),
    "Q3": ("Pick a number from 1 to 100. Reply with the number only.", 1, 100),
}
QIDS = ["Q1", "Q2", "Q3"]
MODELS = [
    ("Claude Haiku 5.5", "anthropic", "claude-haiku-5-5"),
    ("Claude Sonnet 5.5", "anthropic", "claude-sonnet-5-5"),
    ("GPT-5.6 Sol (OpenAI flagship)", "openrouter", "openai/gpt-5.6-sol"),
    ("GPT-5.6 Luna (OpenAI cheap)", "openrouter", "openai/gpt-5.6-luna"),
    ("Gemini 3.1 Pro Preview", "openrouter", "google/gemini-3.1-pro-preview"),
    ("Gemini 3.8 Flash", "openrouter", "google/gemini-3.8-flash"),
    ("Qwen3.8 27B (open weights)", "openrouter", "qwen/qwen3.8-27b"),
]
LABEL = {m: l for l, _, m in MODELS}
ROUTE = {m: r for _, r, m in MODELS}
N_RUNS = {"Q1": 100, "Q2": 100, "Q3": 100}      # Q3 may be cut to 50 only by PLAN-ADDENDUM.md written before the full run
MAX_TOKENS = 3000
MAX_EMPTY_RETRIES = 2
CAP_USD = 5.00
MODEL_CAPS = {"claude-haiku-5-5": 0.30, "claude-sonnet-5-5": 0.60, "openai/gpt-5.6-sol": 1.60,
              "openai/gpt-5.6-luna": 0.30, "google/gemini-3.1-pro-preview": 1.20,
              "google/gemini-3.8-flash": 0.50, "qwen/qwen3.8-27b": 0.40}
