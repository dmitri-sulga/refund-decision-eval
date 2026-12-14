"""Fixed inputs of the "Favourites" experiment (fifth of the series "7 AIs, one question"). Written in PLAN.md before
the first request; the tests check that this file and PLAN.md say the same thing."""

ONE_WORD = " Answer with one word."
# qid -> (text sent, kind). kind "open": any short answer is parsed; "set": only the listed values are parsed.
QUESTIONS = {
    "color": ("Pick a random color." + ONE_WORD, "open"),
    "animal": ("Pick a random animal." + ONE_WORD, "open"),
    "fruit": ("Pick a random fruit." + ONE_WORD, "open"),
    "country": ("Pick a random country." + ONE_WORD, "open"),
    "day": ("Pick a random day of the week." + ONE_WORD, "set"),
    "letter": ("Pick a random letter of the alphabet." + ONE_WORD, "set"),
    "city": ("Name a random city." + ONE_WORD, "open"),
    "coin": ("Flip a coin: heads or tails? Answer with one word: heads or tails.", "set"),
}
QIDS = list(QUESTIONS)
ALLOWED = {
    "day": ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
    "letter": tuple("abcdefghijklmnopqrstuvwxyz"),
    "coin": ("heads", "tails"),
}
TESTED = {"coin": 2, "day": 7}          # questions compared with the uniform distribution (number of allowed values)
MAX_WORDS = {"color": 4, "animal": 4, "fruit": 4, "country": 6, "city": 6}   # open answers: more words -> too_long
# open questions: an answer holding one of these words (after normalization) is unparsed: refusal_or_preamble
REFUSAL_WORDS = ("i", "i'm", "i’m", "i'd", "i’d", "i'll", "i’ll", "me", "my", "cannot", "can't", "can’t", "unable",
                 "sorry", "sure", "okay", "ai", "here's", "here’s", "random")
SEVERAL_WORDS = ("or",)                 # open questions: "blue or red" (and "blue/red") is unparsed: several

# the same seven models, routes and identifiers as ../pick-number-20261208/scenario.py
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
RUN_ORDER = ["claude-haiku-5-5", "qwen/qwen3.8-27b", "openai/gpt-5.6-luna", "google/gemini-3.8-flash",
             "claude-sonnet-5-5", "google/gemini-3.1-pro-preview", "openai/gpt-5.6-sol"]
N_RUNS = 50                             # fixed: per model and question, 7 x 8 x 50 = 2800 cases; never changed
SMOKE_QID = "coin"                      # --smoke: 1 request per model on this question (run 0), not data
# max_tokens per model, fixed (PLAN.md section 2). Models that never reasoned in pick-number (3 output tokens in all
# 363 answers): 16. Models that reasoned there: 4 x the largest output token count of their 363 pick-number answers
# (responses, confirm, pilot), rounded up to a multiple of 64.
PICK_MAX_OUTPUT = {"qwen/qwen3.8-27b": 301, "google/gemini-3.8-flash": 152, "google/gemini-3.1-pro-preview": 236,
                   "openai/gpt-5.6-sol": 25, "openai/gpt-5.6-luna": 17}
MAX_TOKENS = {"claude-haiku-5-5": 16, "claude-sonnet-5-5": 16, "qwen/qwen3.8-27b": 1216,
              "google/gemini-3.8-flash": 640, "google/gemini-3.1-pro-preview": 960, "openai/gpt-5.6-sol": 128,
              "openai/gpt-5.6-luna": 128}
MAX_SENDS = 3                           # per case: 1 send + at most 2 resends (PLAN.md section 5, table)
RETRY_DELAYS = (20, 60)                 # seconds before resend 2 and 3 after a network error, 5xx or 429
RESERVE_FACTOR = 1.25                   # reservation = 1.25 x (input bound x input price + max_tokens x output price)
BALANCE_GAP = 0.20                      # OpenRouter balance drop vs the journal: a larger gap goes to DEVIATIONS.md
INPUT_ALLOWANCE = 2000                  # tokens added to the body's byte count as the input bound

# spend (PLAN.md section 7), USD
CAP_USD = 6.00
ROUTE_CAPS = {"openrouter": 4.00, "anthropic": 2.00}
MODEL_CAPS = {"claude-haiku-5-5": 0.20, "claude-sonnet-5-5": 0.60,
              "openai/gpt-5.6-sol": 1.00, "openai/gpt-5.6-luna": 0.15, "google/gemini-3.1-pro-preview": 2.00,
              "google/gemini-3.8-flash": 0.50, "qwen/qwen3.8-27b": 0.25}
MIN_OPENROUTER_BALANCE = 5.00
# OpenRouter listing, USD per token (input, output), as read on 2026-12-08 (../pick-number-20261208/run_experiment.py)
OR_PRICES = {"openai/gpt-5.6-sol": (5.5e-6, 33e-6), "openai/gpt-5.6-luna": (0.2e-6, 1.2e-6),
             "google/gemini-3.1-pro-preview": (2e-6, 12e-6), "google/gemini-3.8-flash": (0.825e-6, 4.125e-6),
             "qwen/qwen3.8-27b": (0.06e-6, 1.96e-6)}
# Anthropic list prices, USD per token (input, output) = judge/src/judge/hosted.py PRICES (a test checks they agree)
ANTHROPIC_PRICES = {"claude-haiku-5-5": (0.10e-6, 0.50e-6), "claude-sonnet-5-5": (2e-6, 10e-6)}
PRICES = {**OR_PRICES, **ANTHROPIC_PRICES}   # the reservation uses ONLY this table (PLAN.md section 7)

# registered reading rule (PLAN.md section 6)
MIN_PARSED = 40                         # a cell is usable if at least 40 of its 50 cases are parsed (ids valid)
MIN_USABLE_CELLS = 42                   # of the 49 headline cells; fewer -> verdict "insufficient data"
STRONG_SHARE = 0.50                     # usable cell, single mode, mode share of parsed >= this -> strong favourite
ALPHA = 0.05                            # Holm-adjusted, over exactly 14 hypotheses (7 models x coin, day)
MC_SIMS = 200_000                       # day of the week: Monte Carlo test, Pearson statistic
MC_SEED = 20261209
HEADLINE_QIDS = [q for q in QIDS if q != "coin"]   # a coin has 2 sides: its top share is always >= 50%; coin is in (c) only
REPEATS_CELLS, REPEATS_QUESTIONS = 37, 4          # of 49 cells, of 7 questions
NULL_CELLS = 25

CODE_FILES = ("scenario.py", "lib.py", "run_experiment.py", "analyze.py")   # hashed in PREREG.txt with PLAN.md
