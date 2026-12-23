# Nightperch

A local-first AI workbench for Windows, written in Rust + iced. Chat with models running on your own GPU, give them
tools scoped to a project folder, and let them remember and learn.

![Chat: the model writing a file, with live line counts and its task list](docs/chat.png)

![Models: recommendations for this PC from the Nightperch Engine](docs/models.png)

## Download
Get the installer from [Releases](https://github.com/quietsource/Nightperch/releases). The builds are not code-signed, so
Windows SmartScreen may warn you the first time.

## What it does
- **Two local engines** – llama.cpp (set up automatically for your GPU: CUDA, Vulkan or CPU) and the bundled Nightperch Engine.
- **Model browser** – search Hugging Face, see per-quantization sizes and fit hints, download with pause and resume.
- **Per-model settings** – context, GPU offload, batching, KV cache quantization, sampling and more.
- **Projects and gated tools** – file, shell, browser, PC-control and MCP tools, confined per project, with ask-first approvals.
- **Private web search** – a bundled [SearXNG](https://github.com/searxng/searxng) starts when the model searches and is
  torn down when its turn ends. It listens on 127.0.0.1 only, on a random port, behind a per-session key. Nothing to
  install; click the globe in the composer to use it.
- **Live tool activity** – file edits, commands and the task list appear while the model is still writing them.
- **Memory** – full message log with search; each turn's context is budgeted from facts, summary, recent turns and recall.
- **Skills and MCP** – reusable `.md` skills, plus stdio and HTTP MCP servers.
- **API endpoints** – OpenAI-compatible and Anthropic-compatible servers, if you want them.
- **Always close by** – system tray and a global hotkey (Ctrl+Alt+N).

## Build
You need Rust (MSVC toolchain) and the Visual Studio C++ build tools.

```powershell
cargo run --release
```

The Nightperch Engine lives in `engine/` as its own workspace:

```powershell
cd engine
cargo build --release -p perchcore-service-server --bin perchcore-inference
```

Web search needs its bundle in `dist/search` (uv, a uv-managed Python, SearXNG and its dependencies, all pinned):

```powershell
.\build-search.ps1
```

The installer script is `installer/nightperch.iss` (Inno Setup). It expects a built engine in `dist/engine` and the
search bundle in `dist/search`.

`env.ps1`, `run.ps1` and `build.ps1` are for keeping the whole toolchain and app data inside a local `.tools/` folder;
skip them if you use a normal Rust install.

## Data
Models, chats, skills and settings are kept in `%LOCALAPPDATA%\Nightperch`, or in `NIGHTPERCH_HOME` if set.

## Version control
This repository is developed with [Jujutsu](https://github.com/jj-vcs/jj). Plain Git works too.

## License
Nightperch is licensed under the [GNU General Public License v3.0](LICENSE).

The engine in `engine/` is a modified fork of an Apache License 2.0 project and remains under Apache-2.0; see
[engine/LICENSE](engine/LICENSE) and [engine/NOTICE](engine/NOTICE). Other bundled third-party code keeps its own
license notices.

The installer also carries, as separate programs: [SearXNG](https://github.com/searxng/searxng) (AGPL-3.0, shipped as
unmodified source), [uv](https://github.com/astral-sh/uv) (MIT or Apache-2.0) and
[CPython](https://www.python.org) (PSF license) with its packages under their own licenses.

---
Author: quietsource
