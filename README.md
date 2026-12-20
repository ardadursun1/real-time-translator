# Real-Time Multi-API Subtitle Translator

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6?logo=windows&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6%20%2B%20qasync-41CD52?logo=qt&logoColor=white)
![External Capture](https://img.shields.io/badge/Capture-External%20Only%20(Anti--Cheat%20Friendly)-success)
![License](https://img.shields.io/badge/License-MIT-blue)

A general-purpose, external real-time screen subtitle reader and multi-API AI translation overlay for Windows 10/11. Translate on-screen captions across **movies, videos, live streams, online lectures, desktop apps, and PC games** lacking Turkish (or custom target language) localization.

It operates **entirely outside the target application**—no DLL injection, no memory reading, and no file modification—combining a low-latency local computer-vision pipeline with a 3-layer zero-cost cache and parallel LLM orchestration.

### Supported Use Cases
- **Movies, Videos & Live Streams:** Translate burned-in (hardsub) videos, foreign-language livestreams, lectures, and media players in real time.
- **PC Games & Visual Novels (Anti-Cheat Friendly):** External screen capture + click-through overlay keeps game files and memory untouched while handling typewriter dialogue effects and UI action prompts.
- **Desktop Applications:** Read and translate captions or notifications from any windowed or borderless desktop app.

---

> [!IMPORTANT]
> **Display Mode Requirement:** Windows Exclusive Fullscreen bypasses the Desktop Window Manager (DWM). For fullscreen games or video players, use **Borderless Windowed** (or **Windowed**) mode so the transparent click-through overlay can render on top without stealing focus.

---

## Getting a Free API Key (BYOK)

This app uses a **Bring Your Own Key (BYOK)** model—your API keys stay locally on your machine (`config/user_settings.json` or `.env`) and are sent only to the provider you configure.

### Option 1: Free Start with NVIDIA NIM (Recommended)
NVIDIA provides free cloud inference endpoints that work directly with the app's OpenAI-compatible client:

1. Go to **[build.nvidia.com](https://build.nvidia.com)** and sign in (or create a free NVIDIA account).
2. Click your profile menu in the top-right corner and select **API Keys** (or open any model page and click **Get API Key**).
3. Click **Generate API Key** and copy the key starting with `nvapi-...`.
4. Open **RealTimeTranslator**, go to **API Providers (BYOK)** → **NVIDIA NIM**, paste your key into **API Key** (pre-configured with fast Tier-1 + contextual Tier-2 models), and click **Save & Apply**.

> **Tip on Rate Limits:** Free NVIDIA NIM accounts typically allow up to ~40 requests/minute (limits may vary by account). Combined with the 3-layer local cache, this is plenty for most movies, streams, and story-driven games. If you hit rate limits (`429`) during rapid dialogue, switch **Translation Strategy** to **Smart Single** (1 request per line instead of 2) or pair NVIDIA NIM with a second provider.

### Option 2: Other Supported Providers
Configure any of the following in the **API Providers (BYOK)** tab—you can also mix providers across Tier-1 and Tier-2:

- **Google Gemini:** Get a free-tier API key from [Google AI Studio](https://aistudio.google.com/apikey).
- **OpenAI / Groq / OpenRouter:** Enter your key, `Base URL`, and `Model` name under the **OpenAI-Compatible** section.
- **Anthropic Claude & DeepL:** Supported natively via their respective fields.
- **Local / Offline (Ollama):** Point the Ollama provider to your local server for offline translation without cloud rate limits—pre-tuned with automatic VRAM `keep_alive` (`15m`), low-latency decoding parameters, and live token-by-token overlay streaming (no custom `Modelfile` needed).

---

## Quick Start (Windows `.exe`)

No Python installation required:

1. Download **`RealTimeTranslator.exe`** from the [**Releases**](https://github.com/ardadursun1/real-time-translator/releases) page and launch it.
2. Open the **API Providers (BYOK)** tab, paste your API key (see above), and click **Save & Apply**.
3. If using a fullscreen game or media player, switch it to **Borderless Windowed** mode.
4. Click **Open / Lock Positioner (F9)** (or press **`F9`**) to place the **Blue OCR Box** tightly over the source subtitles and the **Green Overlay Box** where you want translations displayed (even directly on top). Press **`F9`** again to lock.
5. Click **Start Translation** (minimize `_` to keep running in the background; click `X` to exit completely).

> [!NOTE]
> **Windows SmartScreen:** Because `RealTimeTranslator.exe` is an unsigned open-source binary built with PyInstaller, Windows Defender SmartScreen may show an *"Unknown publisher"* warning on first launch. You can click **More info → Run anyway**, or inspect the code and run/build it directly from Python below.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Screen Capture<br/>DXGI (dxcam) / GDI Fallback<br/>10-15 FPS + Pixel Diff"] --> B["Preprocess<br/>Bright/Color Mask + 2-3 Frame<br/>Stabilizer + 2x Upscale"]
    B --> C["Hybrid OCR + Garbage Filter<br/>WinRT Native (15-30ms)<br/>or RapidOCR (ONNX)"]
    C --> D["Content-Aware Debouncer<br/>Game (Typewriter) or<br/>Video (Instant Fast-Cut)"]
    D --> E{"3-Layer Zero-Cost<br/>Filter (<2 ms)"}
    E -- "Hit (0 API Cost)" --> H["Click-Through Overlay<br/>TopMost + 50ms Stream Throttle<br/>WDA_EXCLUDEFROMCAPTURE"]
    E -- "Miss" --> F["Multi-API Router<br/>Pre-Router + Stale Guard<br/>+ Ollama Live Stream"]
    F --> G["Deterministic<br/>Local Judge (<2 ms)"]
    G --> H
    G -. "<= 8 words auto-learn" .-> E
```

### Typical Latency Budget
*(Measured on Windows 10/11 desktop hardware; actual timings vary by ROI size, GPU/CPU load, and OCR backend.)*

| Stage | Typical Latency | Notes |
|---|---|---|
| Frame Diff Check | `< 0.5 ms` | Skips unchanged frames with minimal CPU/GPU usage |
| Preprocess (Mask + 2x Cubic + Pad) | `0.7 – 2.5 ms` | Isolates white/yellow glyphs from noisy video or game backgrounds |
| Windows Native OCR (`WinRT`) | `10 – 30 ms` | Zero-install OS engine; optional `RapidOCR` for stylized/decorative fonts |
| 3-Layer Zero-Cost Pre-Filter | `0.03 – 1.5 ms` | Short-circuit RAM lookup + async SQLite WAL persistence |
| Deterministic Local Judge | `< 0.5 ms` | Scores glossary adherence, source leakage, length ratio & chatter |

---

## Key Engineering Highlights

- **External & Self-Capture Proof (`WDA_EXCLUDEFROMCAPTURE`):**
  Uses `TopMost | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` so mouse clicks pass straight through to the underlying video player, browser, or game without stealing focus. Applies Win32 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` so you can place the translated subtitle box **directly on top of** the original subtitle region without the capture engine reading its own overlay.
- **Per-Monitor DPI Awareness V2 & Hybrid GPU Resilience:**
  Initializes `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` prior to Qt creation so 125% / 150% Windows scaling keeps ROI coordinates aligned. Safely probes DXGI Desktop Duplication and falls back to 64-bit GDI `BitBlt` on hybrid-GPU (Optimus) laptops.
- **Bright Subtitle Mask, Temporal Stabilization & OCR Garbage Filter (`core/preprocess.py`, `core/ocr/base.py`):**
  - **Bright Subtitle Mask (`bright`):** Channel-aware White Top-Hat local contrast + dark-outline detection isolates white and yellow subtitles over bright clouds, saturated skies, and noisy action scenes while cleaning micro-speckles without eroding punctuation dots.
  - **Multi-Frame Temporal Stabilization:** Optional 2–3 frame ring buffer strips moving background clutter while immediately resetting on foreground text transitions (`0%` subtitle ghosting).
  - **Deterministic OCR Garbage Filter:** Trims frame border artifacts (`|`, `_`, `■`) and drops non-linguistic symbol noise or low-confidence fragments before they reach the debouncer or API router.
- **Content-Aware Debounce Profiles (`core/debounce.py`):**
  - **Game / Typewriter Mode (`game`, default):** Waits for character-by-character progressive text (`200 ms` stability window, OCR glyph-flicker folding, early sentence commit on `.` / `?` / `!`, and `350 ms` blank-screen grace period).
  - **Video / Movie Instant Mode (`video`):** Optimized for hardsub videos, films, and livestreams—confirms new captions in 2 consistent frames (`~80–95 ms`) to filter 1-frame OCR glitches, triggers immediate transitions on abrupt line cuts regardless of word overlap, and clears the overlay without delay when captions vanish.
- **3-Layer Zero-Cost Pre-Filter (`core/zero_cost_filter.py`):**
  1. **L1 Regex Prompt Engine:** Instantly translates interactive prompts (`"Press E to interact"`, `"Hold Left Shift to sprint"`) via `config/default_actions.json` while ignoring regular dialogue sentences.
  2. **L2 Automatic `<NUM>` Masking:** Masks dynamic numbers (`"You gained 420 XP"` → `"You gained <NUM> XP"`) for $O(1)$ RAM dictionary hits.
  3. **L3 Fuzzy Cache (`RapidFuzz >= 90%`):** Absorbs single-character OCR typos (`"You galned 420 XP"`).
  Short recurring strings (`<= 8` words) returned by APIs are automatically masked and persisted per profile in `data/cache.db` (SQLite WAL, 2,500-entry LRU).
- **Multi-API Orchestration, Stale Guard & Circuit Breaker (`core/router.py`, `core/judge.py`):**
  - **Progressive Refinement (Default):** Fires a fast tier-1 model and a contextual tier-2 LLM in parallel. Renders the fast reply immediately, then upgrades the overlay if the contextual LLM scores higher in the **Local Judge** and differs meaningfully (`< 85%` similarity).
  - **Bounded Window & Smart Single:** Alternative 175 ms patience-window race or cost-optimized single-provider routing.
  - **Stale Guard (`generation_id`):** Monotonically increasing ID cancels and discards in-flight responses as soon as a new subtitle appears.
  - **Circuit Breaker:** Temporarily sidelines a provider for 60 seconds after consecutive HTTP errors (`429`/`5xx`) or when its 5-request rolling latency exceeds `1500 ms`.
  - **TTL-Aware Rolling Context & Custom Profile Glossary (`core/context_manager.py`):** Configurable `0–5` turn ring buffer (default `3`, `0` = off) with automatic `50s` silence TTL expiry, profile/language switch reset, and UI-prompt isolation so cached HUD prompts never pollute dialogue context, alongside mandatory per-profile glossary rules (`config/profiles/<profile>.json`).
  - **Local Ollama Optimization & Live Streaming (`providers/ollama_provider.py`, `ui/overlay.py`):** Injects `keep_alive` (`15m`) and tuned subtitle decoding options (`temperature=0.15`, `top_p=0.85`, `num_ctx=1024`, `num_predict=128`, `repeat_penalty=1.08`) directly in `/api/chat` requests. Streams NDJSON tokens live to the overlay via a thread-safe `50 ms` Qt throttle—cancelling and closing the HTTP stream immediately on new `generation_id` preemption, and committing to Local Judge, SQLite cache, and rolling context only when the stream finishes intact.
- **Bilingual UI (EN / TR) & Safe Startup (`core/i18n.py`):**
  Automatically matches your Windows system language (English default, Turkish supported) and allows live switching in Settings. Launches with translation **paused by default** so you can align boxes with `F9` before starting, with a dedicated **Start / Stop Translation** toggle, automatic whitespace trimming on pasted API keys, standard taskbar minimize (`_`), and clean exit (`X`).

---

## Installation from Source

### Prerequisites
- **Windows 10 (1903+) or Windows 11** (64-bit)
- **Python 3.11+**
- Windows OCR language pack installed for the on-screen source language (e.g., `en-US` is pre-installed on most systems; verify with `python main.py --list-langs`).

### Setup
```powershell
git clone https://github.com/ardadursun1/real-time-translator.git
cd real-time-translator

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Optional)* For heavily stylized or decorative fonts, install the ONNX-based RapidOCR fallback:
```powershell
.\.venv\Scripts\python.exe -m pip install rapidocr-onnxruntime
```

*(Optional)* Developer `.env` setup (instead of entering keys via the GUI):
```powershell
Copy-Item .env.example .env
# Edit .env and add NVIDIA_NIM_API_KEY / GEMINI_API_KEY / etc.
```

### Running
```powershell
# Standard launch (opens Control & Settings window with translation paused)
.\.venv\Scripts\python.exe main.py

# Interactive typewriter subtitle simulator (for desktop testing)
.\.venv\Scripts\python.exe -m tests.typewriter_demo
```

### Useful CLI Overrides
| Flag | Description |
|---|---|
| `--settings` | Explicitly open the graphical Settings window on startup |
| `--setup` | Start directly in `F9` region positioning mode |
| `--profile <name>` | Activate a specific profile (`config/profiles/<name>.json` + isolated SQLite table) |
| `--strategy {progressive,bounded_window,smart_single}` | Override multi-API execution strategy |
| `--mode {game,video}` | Select `game` (typewriter dialogue) or `video` (instant fast-cut subtitles) |
| `--ocr {winrt,rapidocr}` | Select Windows Native OCR or RapidOCR (ONNX) |
| `--color {gray,bright,white,yellow}` | Select grayscale, bright white+yellow contrast mask, or single-color HSV mask |
| `--stabilize` | Enable 2–3 frame anti-ghosting temporal background stabilization |
| `--style {band,outline}` | Choose semi-transparent dark band or high-contrast outlined text |
| `--list-langs` | Print installed Windows Native OCR language tags and exit |

---

## Building a Standalone Windows `.exe`

Package the translator into a single executable (`dist/RealTimeTranslator.exe`) using `PyInstaller`:

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe build.py
```

- Automatically bundles `config/default_actions.json`, `config/locales/`, and WinRT bindings.
- **Secret Exclusion:** `build.py` excludes `.env`, `config/user_settings.json`, `data/cache.db`, and logs from the executable. Runtime settings and SQLite caches are created cleanly beside `RealTimeTranslator.exe`.

---

## Project Structure

```text
real-time-translator/
├── config/
│   ├── default_actions.json      # Action prompt verbs & seed <NUM> templates
│   ├── locales/                  # UI localization files (en.json, tr.json)
│   └── profiles/                 # Per-profile glossary JSON files
├── core/
│   ├── i18n.py                   # Lightweight JSON localization & system locale detector
│   ├── capture.py                # DXGI (dxcam) + GDI fallback & pixel-diff detector
│   ├── preprocess.py             # Bright/HSV masking, temporal stabilizer, 2x upscale & pad
│   ├── ocr/
│   │   ├── base.py               # BaseOCR interface, border trimmer & OCR garbage filter
│   │   ├── winrt_ocr.py          # Windows.Media.Ocr async engine
│   │   └── rapid_ocr.py          # Optional lazy-loaded RapidOCR (ONNX) engine
│   ├── debounce.py               # Game (typewriter) & Video (instant fast-cut) state machine
│   ├── zero_cost_filter.py       # 3-layer RAM filter + async SQLite WAL LRU cache
│   ├── context_manager.py        # TTL rolling context window (0-5 turns) & glossary loader
│   ├── judge.py                  # Deterministic <2ms Local Judge scoring engine
│   └── router.py                 # Multi-API orchestrator, Stale Guard & Circuit Breaker
├── providers/                    # Async httpx clients (OpenAI/NIM/Groq, Gemini, Claude, DeepL, Ollama)
├── ui/
│   ├── overlay.py                # Click-through TopMost overlay (WDA_EXCLUDEFROMCAPTURE)
│   ├── region_selector.py        # F9 dual-box positioning UI & global hotkey handler
│   └── settings_window.py        # Control & Settings GUI, profile editor & System Tray icon
├── tests/                        # Unit & latency test suites + desktop subtitle simulator
├── build.py                      # One-click PyInstaller build & secret-exclusion check
├── real_time_translator.spec     # PyInstaller single-file Windows spec
└── main.py                       # Per-Monitor DPI V2 init, qasync loop & hot-reload runtime
```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## License

Released under the [MIT License](LICENSE).
