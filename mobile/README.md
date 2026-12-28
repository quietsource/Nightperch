# Nightperch for Android

Nightperch as an Android device assistant. The interface is Rust and [iced](https://iced.rs); tool-call
parsing, the model client, downloads, document reading, scheduling and secrets are the desktop app's own
files. The Java in `java/` is only what Android will not let native code do.

## What it does

- Chat with a model on the phone (llama.cpp) or with a provider, your PC included.
- Be the device assistant: a card over any app on a dimmed screen with a moving color glow, after
  AnythingLLM Mobile's and Circle to Search. Type or talk, share what is on the screen, ask about a
  photo or picture, or hold a live voice conversation.
- "Ask Nightperch" on selected text, the share sheet, a Quick Settings tile and a home screen widget.
- Phone tools: apps, links, alarms, timers, calendar, contacts, messages and email (you press send),
  dialler, directions, torch, volume, media, notifications, clipboard, settings pages.
- Screen control through an accessibility service, off until you turn it on.
- Documents (PDF, Word, Excel, slides, e-books, text), memory, skills, workspaces, scheduled requests,
  MCP servers over HTTP, export and branching of chats.
- One column on phones; two panes on unfolded foldables, tablets and landscape.

Approvals have three levels: never ask (the default), ask only for what reaches other people or apps, or
always ask. Nightperch never presses its own buttons, at any level.

## Building

Needs Android SDK (build-tools 35, platform 35), NDK 27, a JDK 17, Rust with the
`aarch64-linux-android` target, Python with `lief`, and llama.cpp's `android-arm64` release unpacked in
`../.tools/android/llama-arm64`. Then:

    powershell -File build.ps1

The APK lands in `../dist`. It is signed with a key kept in `../.tools/android`; updates must be signed
with the same key, so back it up.

Android 11 or later, 64-bit ARM.

## iced on Android

Uses [Santuzius/iced_android](https://github.com/Santuzius/iced_android) and its iced fork.
`vendor/iced_wgpu` carries one fix: GPU limits follow the adapter's largest texture, without which a
screen taller than 2048 pixels cannot be drawn on GPUs that fall back to minimal limits.

## Not there yet

- Hinge and tabletop posture are not detected; the panes split by window shape.
- No camera video in live voice (photos can be attached), no QR pairing, no YouTube transcripts.
- Documents are searched by words, not embeddings.

## Licences

GPL-3.0-only. Includes llama.cpp (MIT), iced (MIT) and Twemoji (CC-BY 4.0, by Twitter).
