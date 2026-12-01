# Canon: a continuity checker for AI microdrama scripts

AI microdramas are generated from their scripts: a voice says every word as written, voices are cast per speaker label, and video is drawn from each heading and description. A slip in the script therefore becomes an audible or visible error.

Canon finds those slips before generation:

- one person, family, house or place spelled several ways
- one character speaking under several speaker labels (or one label for two people)
- a day/night or building change across a cut the script calls continuous
- a misspelled word inside a spoken line
- inconsistent header spelling

Code finds every candidate and every location. A model only judges what code found, from snippets code picked. Code vetoes impossible merges. A person approves each fix before anything is patched.

Live app: https://canon-krishnachaitkc.streamlit.app · Prototype: this repository, with the run steps below. The solution doc is a 2-page PDF in the submission.

## Run

Windows:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

macOS or Linux: use `.venv/bin/pip` and `cp` instead.

Add a key to `.env` only for the model you use. `GEMINI_API_KEY` is free; `DEEPSEEK_API_KEY` is paid but cheap. Code-only mode needs no key and sends nothing.

```
python -m canon doctor --input samples/ravenscar
python -m canon run --input samples/ravenscar --out out/s --no-model
python -m canon run --input samples/ravenscar --out out/s --model gemini/gemini-3.5-flash-lite
python -m canon connect --api-key-env MY_KEY      # recognise any key, pick a model, one test call
python -m canon smoke --model openai/<model> --base-url <url> --api-key-env MY_KEY   # 5-second check first
python -m canon run --input show.zip --out out/x --model openai/<model> --base-url <url> --api-key-env MY_KEY
python -m canon patch --run out/s --approvals approvals.json
streamlit run app.py
python -m pytest tests -q
```

- Run `doctor` first on any new show: it reports parse coverage and the format report. The parser expects the script format of the input pack (scene heading, scene start/end, `**SPEAKER (tone):**`, `Start: | End:`).
- A run writes `findings.csv`, `cast.csv`, `summary.md`, `report.html` and `manifest.json` (calls, tokens, seconds, cost).
- `patch` needs `approvals.json` from the app or written by hand, e.g. `{"F0003": true}`. Without it, it stops with an error.
- `--model` swaps the judge (`openai/`, `anthropic/`, `gemini/` or `deepseek/` + the model name); `--base-url` and `--api-key-env` point at any OpenAI-compatible endpoint, or a gateway in front of Claude.
- `--reasoning auto|off|low|medium|high` sets how hard the model thinks on the names and spelling checks (`auto` is the measured default). `--param key=value` adds any other request field.
- If an endpoint rejects a field (`max_tokens` instead of `max_completion_tokens`, an output limit, a reasoning setting, JSON mode), Canon adjusts once, remembers it for the run, and lists it under `note:`.
- `connect` recognises a key by its shape (Claude, OpenAI, DeepSeek, Gemini, OpenRouter, Groq, xAI, NVIDIA, Perplexity, Fireworks, Together, Cerebras, Hugging Face), lists that provider's models, picks one and makes one test call. An unknown key is offered to OpenAI, DeepSeek, Anthropic, Gemini and OpenRouter in turn (a free "list models" call, no script text); `--no-probe` turns that off. `--text` takes a URL or a whole curl/Python example, for a private gateway.
- In the app, **My AI key** does the same: paste the key, press **Connect**, then **Check script**.

## How to use the app

1. **Pick an input.** Try the bundled four-episode sample, or upload your own `.zip` or `.txt` scripts.
2. **Pick a model.** *No AI* needs no key and sends nothing. *Gemini* is free. *My AI key* takes any provider's key: Canon recognises it, picks a model and tests it (DeepSeek is cheap and its judge is the most accurate). For a private gateway, also paste its URL or code example.
3. **Run Canon.** A live panel shows the current stage and how many model calls have finished. A full 50-episode show with a reasoning model runs for several minutes; each finished call is cached, so a run that stops resumes where it left off.
4. **Review.** Every finding shows its location, what was found, and the suggested fix, plus whether a rule, the AI judge or a person's check found it. A **What the AI changed** line says what the AI did that code alone would not: look-alike names it kept apart, spell-checker words it cleared, fixes it confirmed (now one click) and what it was unsure about.
5. **Approve.** Tick the findings you agree with, pick a canonical spelling per group, then download `approvals.json` or the patched zip.

Nothing in your scripts changes until you approve a finding and build a patch. The patch writes to a copy.

### If a model run fails

Canon shows the cause in plain words, a short "What to do next" list, and the provider's reply under **Technical details**. The same fields are written to `manifest.json` as `error_title`, `error`, `error_hints` and `error_detail`.

- **HTTP 401 / "rejected the API key"** means the key does not belong to the chosen provider. Leave the key field empty to use the server key, paste the provider's own key, or choose **Code only**.
- **HTTP 402 / "out of credit"** means the provider account needs credit.
- **HTTP 429 / quota** means the free allowance is used up; wait for the reset, switch models, or run **Code only**.
- A key pasted for **DeepSeek** normally starts with `sk-`; a **Gemini** key starts with `AQ.` (new) or `AIza` (older). Any other key: choose **My AI key**; Canon tells you which company it belongs to.

## Changes after submission

The audit of the submitted run (`failures.md` in the raw outputs) listed three failures. All three are fixed on the `post-submission-fixes` branch, and a new step closes most of the speaker-label misses:

- **Who is a role label?** A new judge asks, one role label at a time (MAID, HIGH PRIEST, THE STRANGER), who it is in each episode, using the story around it: the episode summaries, its lines with the lines around them, what the camera shows while it speaks, and other sentences that put its role word next to a character's name. Three tries, majority vote; the co-speaking veto applies per episode. Results are checks for a person, never one-click fixes. This also finds one label used for two people, and takes an episode out of a whole-show merge when the story says it is someone else.
- **Unsure merges now pass the veto.** A person is never asked whether two labels that speak in one scene are one character.
- **A day/night flip is a rule only when the place carries over.** Across a change of room, or when the notes name the time ("the quiet evening"), it is a check: time may really have passed.

On the input pack, scored with the same answer key and matcher: recall 17/24 → 20–21/24 across runs, with no known-wrong fix left in the one-click lane (2 before). The seeded benchmark is unchanged or better (87/94/94%, was 87/90/94%). The identity step adds about 100 small model calls and a few minutes to a 50-episode run.

Kuku's script pack is not in this repository. `samples/ravenscar` is an original four-episode show written for testing.
