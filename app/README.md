---
title: Sign2Speech demo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.13"
app_file: app/space.py
pinned: false
---

# Sign2Speech demo

Upload short sign language videos and run them through the Sign2Speech engine.

**This demo runs in mock mode.** Results marked `[MOCK]` are placeholders, not
translations. There is no trained model behind it yet.

Videos are deleted after each run. Conversations are kept in memory only and end
when you reset the page, close the tab or leave it idle for 30 minutes.
