# Nightperch

A local-first AI workbench for Windows and assistant for Android, written in Rust + iced. Chat with models running on
your own hardware, give them tools, and let them remember and learn.

![Chat: the model writing a file, with live line counts and its task list](docs/chat.png)

![Live conversation: the bird listens and speaks with you](docs/live.png)

![Voice: pick how your assistant sounds](docs/voice.png)

![Models: recommendations for this PC from the Nightperch Engine](docs/models.png)

## Download
Get them from [Releases](https://github.com/quietsource/Nightperch/releases):

- **Windows** – the installer. The builds are not code-signed, so Windows SmartScreen may warn you the first time.
- **Android** – the APK (Android 11 or later, 64-bit ARM). See [mobile/](mobile/README.md).

## New in 0.7.0
**Coding**
- **Task numbers** – a job's steps are numbered down the right of the chat; hover one to read it. The current one
  is bright and finished ones are struck through.
- **Accept or reject** – changed files are counted in the message box. Keep each one, or put it back as it was.
- **Plan first** – a large job shows you an implementation plan as a card in the chat and changes nothing until
  you press Proceed. Click the card to read it all. Turn it off in Settings.
- **Finishes the job** – a model that stops early, only says what it will do, pastes code into the chat or leaves
  tests unrun is sent back, and one that starts repeating itself is stopped.
- **Native tool calling** – in project chats, local and OpenAI-style servers are also given the tools their own way.
- **Tools** – find files by pattern, search with context, numbered reads, several edits at once, move and delete,
  background processes, a code check, and a helper that explores the project and reports back.
- **Language servers** – with rust-analyzer, typescript-language-server, pyright or pylsp, gopls or clangd
  installed, the model sees errors as it edits and can look up where things are defined and used.
- **Project instructions** – `AGENTS.md` or `CLAUDE.md` is followed.

**Chat**
- **Enhance prompts** – a small model on your CPU (Qwen 3.5 2B, a 1.3 GB download) rewrites what you typed to be
  clearer, when you press Enhance or on every send. The chat shows the rewrite, with your words a click away. Off until
  you turn it on.
- Send a message while it works and it goes in at the next step.
- Open an edit to see its diff, branch a chat from any reply, and type `@` to point at a file.
- Optionally use the skills Claude Code, Codex and OpenCode keep on this PC.

**Android**
- **Your PC's models** – scan a code from Settings → API server and the phone answers with the model chosen on
  your PC, at home or anywhere over [Tailscale](https://tailscale.com).
- **Foldables and tablets** – a narrow sidebar that can be hidden, and the room goes to the chat.
- **Leaner** – chat and assistant only. Documents, skills, scheduled requests, tool servers, workspaces, chat
  export, sharing the phone's model to the network and the Hugging Face browser are gone.
- **Crashes** – after one, the app reopens instead of crashing on every launch, and offers a report to copy.

## New in 0.6.4
- **Changed files** – the bar shows just how many files changed. Click it to slide up the list with each file's
  added and removed lines, and click a file to see its diff.
- **Wider side panels** – the undo bar and task list use all the room beside the message box, and long names and
  tasks wrap inside them.
- **Build output** – .NET `bin` and `obj` folders and CMake build folders are no longer counted as changes.

## New in 0.6.3
- **Out of the way** – the undo bar for changed files sits to the left of the message box and the task list to its
  right. Narrow windows stack them above it.
- **Prompt cache readout** – no more "0% reused" between tool calls when the cache was in fact used.
- Tool rows show their line counts once.
- **Android voice** – it is clear when the microphone is listening, the overlay's colors move with your voice and
  with the reply, and speaking in the app chat sends when you stop.
- **Android overlay** – answers without thinking first, keeps replies short, has the model loading as it opens,
  and starts the model again if it stops responding.

## New in 0.6.2
- **Compare** – put any two Hugging Face models side by side without downloading them: benchmarks, real coding
  results, and what llama.cpp and Nightperch Engine would each do with them on this PC at a context you choose.

## New in 0.6.0
- **Studio** – make images, audio, video and 3D on this PC, with their own model library and one gallery. Engines
  and missing model files are fetched the first time they are needed, shown in Downloads, and repaired if they
  break. The model in your chat can make things too, and the result appears there as the picture, video, sound or
  3D model itself.

## New in 0.5.0
- **Select and copy** – drag over the words of a message, a reply or the thinking behind it, then Ctrl+C.

## New in 0.4.0
- **Nightperch for Android** – the same Nightperch as your phone's assistant, with models that run on the phone.
- **Desktop assistant** – a shortcut brings Nightperch up over whatever you are doing; it can look at the screen.
- **Highlight and autocomplete** – act on text selected in any app, or take grey suggestions with Tab. Password boxes
  are never read, and typed text is never sent to an online service.
- **Dictation** – speak into any text box.
- **Workspaces and documents** – a sidebar of workspaces and threads, documents answered from with citations, and
  workspaces made straight from a repository URL, with git tools built in.
- **API server** – an OpenAI-compatible endpoint for your other devices. Off until you turn it on.
- A new look throughout, with the model's reasoning shown as it thinks.

## What it does
- **Two local engines** – llama.cpp (set up automatically for your GPU: CUDA, Vulkan or CPU) and the bundled Nightperch Engine.
- **Model browser** – search Hugging Face, see per-quantization sizes and fit hints, download with pause and resume. A model that can see
  gets its vision file downloaded with it.
- **Per-model settings** – context, GPU offload, batching, KV cache quantization, sampling and more.
- **Projects and gated tools** – file, shell, browser, PC-control and MCP tools, confined per project, with ask-first approvals.
- **Interfaces in the chat (A2UI)** – the model can answer with real controls (forms, choices, sliders, tabs, buttons)
  following [A2UI](https://github.com/a2ui-project/a2ui) 1.0; what you enter goes back to it when you press a button.
  Surfaces are data drawn by Nightperch, never code, and nothing is fetched from the web without your click.
- **Mermaid diagrams** – drawn inside the app (by [merman](https://github.com/Latias94/merman), a Rust port of Mermaid;
  no browser needed), with zoom and pan, PNG and SVG export, and a tool the model uses to check and save them.
- **Receipts** – after work with tools, names, addresses and figures in the answer that appear nowhere in what the model
  read are listed, so you know what to check. Plain text matching, no second model.
- **Flight path** – a full record of every request: what the model was sent, what it thought and said, each tool with its arguments, result, time and who approved it, what was read, changed and run. Open any step, or copy the whole record.
- **Fast downloads** – up to 16 connections per file from Hugging Face, resumable, for Discover and For this PC alike. Add an access token in Settings for gated
  models; it is stored encrypted.
- **Accept or reject** – every file the agent writes, or changes by naming it in a command, waits in the message box until you
  keep it or have it put back, without git. Files you have edited since are left alone. Dependency, build and `.git`
  folders are not covered, nor is anything outside the workspace.
- **Night Shift** – `/schedule weekdays 9am …` runs a request on time, from the tray if need be, loads the model for it,
  frees it afterwards and tells you when it is done. Anything needing approval is refused.
- **Live voice conversations** – press the microphone (or Ctrl+Alt+Space from anywhere) to open a live screen where the
  Nightperch bird listens, thinks and speaks with you. It waits for you to finish your thought and stops when you talk
  over it. First launch offers to install the voice engine (about 1 GB) and pick one of 28 voices; you can also do it
  later in Settings. The conversation is written out under the bird as you both speak;
  it reads its opening words and its final answer aloud, not the working in between, and can be silenced. Pick the model, microphone, speakers and voice on the live screen. Audio never leaves your PC.
  PC and browser control are on there: when it starts working, the window steps aside and the bird moves to a small
  card in the corner, still listening and talking while you watch.
- **Wake word** – name your assistant (Perch, Jarvis or anything you type) and say "Hey <name>" to start talking, even while
  Nightperch is in the tray; **Start voice** on the tray icon does the same. A small model listens for those words only,
  so the microphone stays open while it is on. Turn it off in Settings → Voice.
- **PC control** – it opens, closes and arranges your apps by name, controls volume and music, sees your screen and the controls on it, works your own apps and browser with real clicks and typing
  while you watch, and can be steered by voice as it goes. It can also just point things out and let you do them. While it works, a
  card in the corner shows what it is doing; press Stop or Esc twice to end it, and move the mouse to pause it.
  Sending, paying and deleting wait for your yes (in a live conversation other steps run without asking unless you choose otherwise), and it never types into password fields. Use a vision model so
  it can see the screen; other models work from the list of controls.
- **Browser control** – a separate, clean browser it can read and drive for research (with PC control on, it uses
  your own browser instead).
- **Private web search** – a bundled [SearXNG](https://github.com/searxng/searxng) starts when the model searches and is
  torn down when its turn ends. It listens on 127.0.0.1 only, on a random port, behind a per-session key. Nothing to
  install; click the globe in the composer to use it.
- **Live tool activity** – file edits, commands and the task list appear while the model is still writing them.
- **Memory** – full message log with search; each turn's context is budgeted from facts, summary, recent turns and recall.
- **Skills and MCP** – reusable `.md` skills, plus stdio and HTTP MCP servers.
- **API endpoints** – OpenAI-compatible and Anthropic-compatible servers, if you want them.
- **Updates itself** – once, when it starts, Nightperch asks GitHub whether this repository has a newer release. If so, a
  button in the sidebar shows what changed; press **Update** and it downloads, checks the file against the release's SHA-256,
  installs and reopens. Turn the check off in Settings.
- **Always close by** – system tray and a global hotkey (Ctrl+Alt+N). It can start when you sign in, with its window or in
  the tray. Put away in the tray, it unloads the model once its work is done and loads it again when you next need it.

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
This repository is developed with Yarrow, a Git-compatible version control system. Plain Git works too.

## License
Nightperch is licensed under the [GNU General Public License v3.0](LICENSE).

The engine in `engine/` is a modified fork of an Apache License 2.0 project and remains under Apache-2.0; see
[engine/LICENSE](engine/LICENSE) and [engine/NOTICE](engine/NOTICE). Other bundled third-party code keeps its own
license notices.

Voice is downloaded on request: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0),
[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) voices (Apache-2.0),
[Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) speech recognition (CC-BY-4.0, NVIDIA),
[a sherpa-onnx keyword-spotting model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models) for the wake word,
[SentencePiece](https://github.com/google/sentencepiece) (Apache-2.0),
[Smart Turn](https://github.com/pipecat-ai/smart-turn) (BSD-2-Clause) and
[LiveKit](https://github.com/livekit/python-sdks) audio processing (Apache-2.0).

The installer also carries, as separate programs: [SearXNG](https://github.com/searxng/searxng) (AGPL-3.0, shipped as
unmodified source), [uv](https://github.com/astral-sh/uv) (MIT or Apache-2.0) and
[CPython](https://www.python.org) (PSF license) with its packages under their own licenses.

---
Author: quietsource
