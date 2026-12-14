# Real-Time Multi-API Game Subtitle Translator

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6?logo=windows&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6%20%2B%20qasync-41CD52?logo=qt&logoColor=white)
![Anti-Cheat Safe](https://img.shields.io/badge/Anti--Cheat-Zero%20Injection-success)
![License](https://img.shields.io/badge/License-MIT-blue)

An external, anti-cheat safe real-time subtitle reader and multi-API AI translation overlay for Windows PC games lacking Turkish (or custom target language) localization.

It operates **100% outside the game process**—no DLL injection, no memory reading, and no game file modification—combining a sub-50 ms local computer-vision pipeline with a 3-layer zero-cost cache and parallel LLM orchestration.

---

## Demo

> **[Demo GIF / Screenshot Placeholder]**
> _Drop your recorded gameplay GIF at `docs/demo.gif` showing typewriter dialogue recognition, `F9` dual-box setup, and instant click-through Turkish overlay._

<!-- ![Gameplay Demo](docs/demo.gif) -->

> [!IMPORTANT]
> **Display Mode Requirement:** Because Windows Exclusive Fullscreen bypasses the Desktop Window Manager (DWM), set your target game to **Borderless Windowed** (or **Windowed**) mode so the transparent overlay can render on top without stealing focus.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Screen Capture<br/>DXGI (dxcam) / GDI Fallback<br/>10-15 FPS + Pixel Diff"] --> B["Preprocess<br/>Color/Gray Mask<br/>2x Upscale + 12px Pad"]
    B --> C["Hybrid OCR<br/>WinRT Native (15-30ms)<br/>or RapidOCR (ONNX)"]
    C --> D["Typewriter Debouncer<br/>Idle / Typing / Stable<br/>Early Sentence + Grace"]
    D --> E{"3-Layer Zero-Cost<br/>Filter (<2 ms)"}
    E -- "Hit (0 API Cost)" --> H["Click-Through Overlay<br/>TopMost + NoActivate<br/>WDA_EXCLUDEFROMCAPTURE"]
    E -- "Miss" --> F["Multi-API Router<br/>Pre-Router + Stale Guard<br/>+ Circuit Breaker"]
    F --> G["Deterministic<br/>Local Judge (<2 ms)"]
    G --> H
    G -. "<= 8 words auto-learn" .-> E
```

### Latency Budget
| Stage | Typical Latency | Notes |
|---|---|---|
| Frame Diff Check | `< 0.5 ms` | Skips unchanged frames with near-zero CPU/GPU usage |
| Preprocess (Mask + 2x Cubic + Pad) | `0.7 – 2.5 ms` | Isolates white/yellow glyphs from noisy backgrounds |
| Windows Native OCR (`WinRT`) | `10 – 30 ms` | Zero-install OS engine; optional `RapidOCR` for stylized RPG fonts |
| 3-Layer Zero-Cost Pre-Filter | `0.03 – 1.5 ms` | Short-circuit RAM lookup + async SQLite WAL persistence |
| Deterministic Local Judge | `< 0.5 ms` | Scores glossary adherence, source leakage, length ratio & chatter |

---

## Key Engineering Highlights

- **Zero-Injection & Self-Capture Proof (`WDA_EXCLUDEFROMCAPTURE`):**
  Uses `TopMost | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` so mouse clicks pass straight through to the game without ever dropping focus. Applies Win32 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` so you can place the translated subtitle box **directly on top of** the original subtitle region without the capture engine ever seeing its own overlay (zero infinite-loop risk).
- **Per-Monitor DPI Awareness V2 & Hybrid GPU Resilience:**
  Initializes `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` prior to Qt creation so 125% / 150% Windows scaling never shifts ROI coordinates. Safely probes DXGI Desktop Duplication and falls back to 64-bit safe GDI `BitBlt` on hybrid-GPU (Optimus) laptops.
- **Typewriter-Effect State Machine (`core/debounce.py`):**
  Suppresses mid-typing partial OCR emissions while characters stream onto the screen (`150–250 ms` stability window, OCR glyph-flicker folding, early sentence commit on `.` / `?` / `!`, and a `350 ms` blank-screen grace period to prevent scene-cut flicker).
- **3-Layer Zero-Cost Pre-Filter (`core/zero_cost_filter.py`):**
  1. **L1 Regex Prompt Engine:** Instantly translates action prompts (`"Press E to interact"`, `"Hold Left Shift to sprint"`) via `config/default_actions.json` while rejecting non-key sentences.
  2. **L2 Automatic `<NUM>` Masking:** Masks dynamic numbers (`"You gained 420 XP"` → `"You gained <NUM> XP"`) for $O(1)$ RAM dictionary hits.
  3. **L3 Fuzzy Cache (`RapidFuzz >= 90%`):** Absorbs single-character OCR typos (`"You galned 420 XP"`).
  Short UI strings (`<= 8` words) returned by APIs are automatically masked and persisted per game profile in `data/cache.db` (SQLite WAL, 2,500-entry LRU).
- **Multi-API Orchestration, Stale Guard & Circuit Breaker (`core/router.py`, `core/judge.py`):**
  - **Progressive Refinement (Default):** Fires a fast tier-1 model and a contextual tier-2 LLM in parallel. Renders the fast reply immediately, then smoothly upgrades the overlay only if the contextual LLM scores higher in the **Local Judge** and differs meaningfully (`< 85%` similarity).
  - **Bounded Window & Smart Single:** Alternative 175 ms patience-window race or cost-optimized single-provider routing.
  - **Stale Guard (`generation_id`):** Monotonically increasing ID cancels and discards in-flight responses as soon as dialogue advances.
  - **Circuit Breaker:** Automatically sidelines any provider for 60 seconds after consecutive HTTP errors (`429`/`5xx`) or when its 5-request rolling latency exceeds `1500 ms`.
  - **Sliding Context & Per-Game Glossary (`core/context_manager.py`):** Injects the last 5–8 dialogue turns and mandatory game glossary terms (`config/profiles/<game>.json`) into LLM prompts.

---

## 1-Minute Quick Start (Free NVIDIA NIM API)

You can configure everything from the **System Tray Settings UI**—no command-line flags required:

1. **Get a free API key** from [NVIDIA NIM (`build.nvidia.com`)](https://build.nvidia.com/).
2. **Launch the app** (either `RealTimeTranslator.exe` or `.venv\Scripts\python.exe main.py`).
3. Right-click the **`TR` icon** in the Windows System Tray → **Ayarlar... (Settings)** → **API Sağlayıcıları (BYOK)**.
4. Paste your `nvapi-...` key into **NVIDIA NIM → API Key** (pre-configured with fast `nvidia/nemotron-3.5-lightning-30b-a3b` + contextual `nvidia/nemotron-3.5-super-vl-120b-a12b`) and click **Kaydet ve Uygula (Save & Apply)**.
5. Open your game in **Borderless Windowed** mode, press **`F9`** to drag the **Blue OCR Box** over the game's subtitles and the **Green Overlay Box** wherever you want translations displayed (even directly on top), then press **`F9`** again to lock and play!

*(Supported BYOK providers: **NVIDIA NIM**, **Google Gemini**, **Anthropic Claude**, **OpenAI**, **Groq**, **OpenRouter**, **DeepL**, and offline local **Ollama**.)*

---

## Installation from Source

### Prerequisites
- **Windows 10 (1903+) or Windows 11** (64-bit)
- **Python 3.11+**
- Windows OCR language pack installed for the game's source language (e.g., `en-US` is pre-installed on most systems; verify with `python main.py --list-langs`).

### Setup
```powershell
git clone https://github.com/<your-username>/real-time-translator.git
cd real-time-translator

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Optional)* For heavily stylized fantasy/RPG fonts, install the ONNX-based RapidOCR fallback:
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
# Standard launch (loads saved settings & runs in the System Tray)
.\.venv\Scripts\python.exe main.py

# Open Settings dialog immediately on launch
.\.venv\Scripts\python.exe main.py --settings

# Interactive typewriter subtitle simulator (for desktop testing without launching a game)
.\.venv\Scripts\python.exe -m tests.typewriter_demo
```

### Useful CLI Overrides
| Flag | Description |
|---|---|
| `--settings` | Open the graphical Settings window on startup |
| `--setup` | Start directly in `F9` region positioning mode |
| `--profile <name>` | Activate a specific game profile (`config/profiles/<name>.json` + isolated SQLite table) |
| `--strategy {progressive,bounded_window,smart_single}` | Override multi-API execution strategy |
| `--ocr {winrt,rapidocr}` | Select Windows Native OCR or RapidOCR (ONNX) |
| `--color {gray,white,yellow}` | Apply HSV brightness/color masking before 2x upscaling |
| `--style {band,outline}` | Choose semi-transparent dark band or high-contrast outlined text |
| `--list-langs` | Print installed Windows Native OCR language tags and exit |

---

## Building a Standalone Windows `.exe`

Package the entire translator into a single click-to-run executable (`dist/RealTimeTranslator.exe`) using `PyInstaller`:

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe build.py
```

- Bundles `config/default_actions.json` and WinRT bindings automatically.
- **Security Guarantee:** `build.py` verifies that `.env`, `config/user_settings.json`, and `data/cache.db` are **never** bundled into the executable. Runtime configs and SQLite caches are stored cleanly beside `RealTimeTranslator.exe`.

---

## Project Structure

```text
real-time-translator/
├── config/
│   ├── default_actions.json      # Base game verbs & seed <NUM> templates
│   └── profiles/                 # Per-game glossary JSON files
├── core/
│   ├── capture.py                # DXGI (dxcam) + GDI fallback & pixel-diff detector
│   ├── preprocess.py             # HSV color masking, 2x cubic upscale & 12px padding
│   ├── ocr/
│   │   ├── base.py               # BaseOCR interface & multiline noise sanitizer
│   │   ├── winrt_ocr.py          # Windows.Media.Ocr async engine
│   │   └── rapid_ocr.py          # Optional lazy-loaded RapidOCR (ONNX) engine
│   ├── debounce.py               # Typewriter state machine, early commit & grace period
│   ├── zero_cost_filter.py       # 3-layer RAM filter + async SQLite WAL LRU cache
│   ├── context_manager.py        # Sliding dialogue window (5-8 turns) & glossary loader
│   ├── judge.py                  # Deterministic <2ms Local Judge scoring engine
│   └── router.py                 # Multi-API orchestrator, Stale Guard & Circuit Breaker
├── providers/                    # Async httpx clients (OpenAI/NIM/Groq, Gemini, Claude, DeepL, Ollama)
├── ui/
│   ├── overlay.py                # Click-through TopMost overlay (WDA_EXCLUDEFROMCAPTURE)
│   ├── region_selector.py        # F9 dual-box positioning UI & global hotkey handler
│   └── settings_window.py        # Tabbed Settings GUI, profile editor & System Tray icon
├── tests/                        # Unit & latency test suites + typewriter demo window
├── build.py                      # One-click PyInstaller build & secret-exclusion check
├── real_time_translator.spec     # PyInstaller single-file Windows spec
└── main.py                       # Per-Monitor DPI V2 init, qasync loop & hot-reload runtime
```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

---

## License

Released under the [MIT License](LICENSE).
