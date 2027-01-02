# Nightperch for Android

Nightperch as an Android chat app and device assistant. The interface is Rust and [iced](https://iced.rs);
tool-call parsing, the model client and secrets are the desktop app's own files. The Java in `java/` is only
what Android will not let native code do.

## What it does

- Chat with a model on the phone (llama.cpp), on your PC, or with a provider.
- Be the device assistant: a card over any app on a dimmed screen with a moving color glow, after
  AnythingLLM Mobile's and Circle to Search. Type or talk, share what is on the screen, ask about a
  photo or picture, or hold a live voice conversation.
- "Ask Nightperch" on selected text, the share sheet, a Quick Settings tile and a home screen widget.
- Phone tools: apps, links, alarms, timers, calendar, contacts, messages and email (you press send),
  dialler, directions, torch, volume, media, notifications, clipboard, settings pages.
- Screen control through an accessibility service, off until you turn it on.
- Web search and page reading, memory, history.
- Phones get one column; unfolded foldables, tablets and landscape get a narrow sidebar you can hide.

## Using your PC's models

1. On the PC: Settings → API server, turn it on with **Allow other devices**, then **Show code**.
2. Scan the code with the phone's camera, or copy the link and paste it under **Models** in the app.

At home the phone uses your network. To use it from anywhere, install
[Tailscale](https://tailscale.com/download) on both and sign them into the same tailnet; the code then
carries the PC's Tailscale address too, and the app uses whichever answers. The PC must be on with
Nightperch open, and Windows Firewall has to allow it.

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

- Hinge and tabletop posture are not detected.
- No camera video in live voice (photos can be attached).

## Licences

GPL-3.0-only. Includes llama.cpp (MIT), iced (MIT) and Twemoji (CC-BY 4.0, by Twitter).
