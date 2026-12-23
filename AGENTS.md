# AGENTS.md

Version 0.2.31, engine 0.1.89. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/davincinewton/Strata/releases/latest)):
  `Strata-0.2.31-windows-x64-setup.exe`, `Strata-0.2.31-linux-x86_64.AppImage`, `Strata-0.2.31-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/davincinewton/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/davincinewton/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset. A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Current setup defaults and facts (2026-12-23)

- **Qwen4 routed-expert override.** Setup defaults to `--moe-top-k 12` with `--moe-topk-norm-calibration token_alpha`
  (Enter at the question, or `--yes`); an explicit flag wins, an explicit "no" turns it off. Prompt tokens stay at the
  trained width; only decode routes at the override. MTP runs at the override width.
- **Download source.** The default is Hugging Face. `auto` (measuring both hosts) and `modelscope` only when chosen
  explicitly (`--source`, the setting, or the app's Download source).
- **CUDA toolchain.** The pip-wheel compiler is CUDA 13.2.86. On glibc 2.42 or newer (Ubuntu 26.04 ships 2.43) the
  floor is 13.2: CUDA 13.0/13.1 reject glibc 2.42+ headers in compiler identification. Older glibc keeps a present
  13.0.88. The host compiler version is not gated; GCC 15.2 builds fine.
- **Qwen4 engine choice.** Non-AMD cards under 10 GB go to strata-poly; AMD stays on the Strata engine (context
  capped at 256K under 12 GB); otherwise setup asks, default Strata. In a source checkout the qwen4-lite engine is
  built locally by default on CUDA and HIP, and the build stamp is only trusted when the binary actually carries
  `--moe-top-k`. Poly builds locally from `engine-poly/` on CUDA only; an HIP poly run with the override fails
  plainly instead of writing a config for an unverified component.
- **Unsloth GGUF pins.** The Qwen4-35B-A3B GGUFs are pinned to Unsloth Dynamic v3.1 (revision
  `3260a77d6f04ad2a5b227b1915b6a1d148140fad`); shard 2 (the PLE table) and `mmproj` are unchanged from the
  2026-12-04 pin. UD-Q5_K_XL takes UD-Q6_K_XL's Q8_0 shard 2, so the poly path passes it with `--ple-gguf`.
- **Multi-GPU names.** With more than one card chosen, the run config, start script, log and pack names carry the
  combination, e.g. `strata-qwen4-35b-a3b-ud-q5_k_xl-gpu0-1.json`. A single card keeps the plain name.
- **Verified on hardware.** The 12 GB (RTX 3060) Strata path and the 8 GB (RTX 3060 Ti) poly path were run end to
  end on Ubuntu 26.04 (glibc 2.43, GCC 15.2). MTP experts are resident in VRAM (about 929 MiB), not streamed; the
  main model's experts stream through the expert cache. The HIP path was audited statically only; no AMD card was
  available for a run.
- **fastengine: engine 0.1.89 (upstream v0.2.37).** The main `strata` engine at the `q4_lite` geometry was
  upgraded from upstream `v0.2.37` (`7c98495`, engine 0.1.89); the local `--moe-top-k` patch was re-applied on
  top. The standalone `engine/src/q4lite/` host is kept but marked unused: setup never builds it, and the main
  engine still links four shared CPU sources from it (`q4_moe_cpu*.cpp`, `q4_file.cpp`). `engine-poly/` is
  untouched. Two build fixes were needed for nvcc 13.2: a missing `router_top10.hpp` include in `prefill.cpp`,
  and an upstream `qsa_decode_attn.cu` probe that does not compile under nvcc 13.2.
- **fastengine: Unsloth-only Qwen4 catalog, MTP only.** Qwen4-35B-A3B offers only the six Unsloth UD GGUF builds
  (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS, UD-Q5_K_XL, UD-Q6_K_XL, UD-Q8_K_XL). The `.strata` tiers (Compact / Balanced /
  Ultra) and the GSQ-RCO builds are deleted from the catalog, with their install code. Qwen4 drafting is MTP only:
  `auto` starts the MTP layer, and an explicit DFlash2 choice falls back to MTP. The Qwen4 DFlash2 pack and the
  BF16/`selq4` selector choice are removed from the Control. Prefill stays at the trained width 8; only decode
  routes at the `--moe-top-k` override.
- **fastengine: measured before / after (2026-12-23).** Same card (RTX 3060 12 GB), same model (UD-Q5_K_XL),
  same config (`--moe-top-k 12`, `token_alpha`, MTP `--spec 3`, KV int8, 1M context), medians of 3 runs with
  distinct prompts per run. Prefill on repetitive text (9,023 tokens): 1,784 tok/s on 0.1.80, 2,098 tok/s on
  0.1.89 (+17.6%). Prefill on diverse `docs/DETAILS.md` text (~19K tokens): 1,351 vs. 1,297 tok/s, within the
  expert-cache warming noise between runs. Decode (256 tokens): 75.1 vs. 74.2 tok/s, draft acceptance ~0.9 on
  both. Only CUDA sm_86 was built and measured; HIP, Metal and SYCL were not built or measured for 0.1.89.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
