---
title: Navagrah
emoji: 🕉️
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
---

# Navagrah - Vedic Astrology & Palmistry Engine

This is the backend and static frontend for **Navagrah**, deployed natively as a Docker Space on Hugging Face.

## Deployment Instructions for Hugging Face

This repository is ready to be pushed to Hugging Face Spaces.

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces).
2. Choose **Docker** as the Space SDK (Blank).
3. Push this repository's files to your new Space via Git or the web UI.
4. **CRITICAL:** Go to the Space's **Settings > Variables and secrets** tab and create a new Secret:
   - Name: `GROQ_API_KEY`
   - Value: *[Your actual Groq API Key]*
5. The Space will automatically build the `Dockerfile` and expose your FastAPI app + HTML frontend on port `7860`.

## Local Development

If you want to run this locally:
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Navigate to `http://localhost:8000`.
