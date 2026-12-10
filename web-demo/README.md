---
title: Anamika
emoji: 🪷
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
short_description: Strip personal details, keep the prose. Runs in-browser.
---

A 0.6B model that rewrites a passage so the personal identifiers are gone and the
sentence still reads. It runs in the browser, on WebGPU where available and WASM
otherwise. Nothing you type leaves the page.

- [Blog post](https://bytebanyan.com/research/posts/anamika.html)
- [Model card](https://huggingface.co/bytebanyan/anamika-0.6b)
- [Dataset](https://huggingface.co/datasets/bytebanyan/anamika-corpus)
- [Source](https://github.com/ByteBanyan/anamika)

First load pulls 652 MB of weights into the browser cache.
