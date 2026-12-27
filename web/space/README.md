---
title: Seda Live v1 WebGPU
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
- atasoglu/seda-live-v1
short_description: Turkish speech-to-speech, fully local with WebGPU
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Seda Live v1 WebGPU

A Turkish speech-to-speech model that thinks while it speaks. It runs fully on your own device, in the browser, with WebGPU: speech recognition, a 4-bit Gemma 4 E2B that thinks before it answers, and speech synthesis. The models are in [atasoglu/seda-live-v1](https://huggingface.co/atasoglu/seda-live-v1); the page downloads 3.8 GB once and keeps it on the device.

It needs a desktop Chrome or Edge with WebGPU and a graphics card with at least 4 GB of memory. The voice is artificial. Nothing that is said leaves the device.
