# Navagrah — Groq Life Reading Generator
# Uses Llama 3 via Groq to synthesize Vedic chart + palm data into narrative readings

import os
from groq import Groq

def generate_reading(
    name: str,
    gender: str,
    vedic_profile: dict,
    palm_lines: dict,
) -> dict:
    """
    Generate a full Navagrah life reading using Groq (Llama 3).
    Returns structured reading with 5 life sections.
    """
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    rasi      = vedic_profile["rasi"]["name"]
    nakshatra = vedic_profile["nakshatra"]["name"]
    pada      = vedic_profile["nakshatra"]["pada"]
    nak_lord  = vedic_profile["nakshatra"]["lord"]
    lagna     = vedic_profile["lagna"]["name"]
    lagna_lord= vedic_profile["lagna"]["lord"]

    planets_str = "\n".join(
        f"  - {p}: {info['rasi']}" for p, info in vedic_profile["planets"].items()
    )

    heart = palm_lines["heart_line"]
    head  = palm_lines["head_line"]
    life  = palm_lines["life_line"]
    fate  = palm_lines["fate_line"]

    prompt = f"""You are Navagrah, an expert Vedic astrologer and palmist with deep knowledge of Jyotish astrology and classical palmistry.

Generate a deeply personal, insightful life reading for {name} ({gender}) based on their Vedic birth chart (Lahiri Ayanamsa) and palm analysis.

== VEDIC BIRTH CHART ==
Rasi (Moon Sign): {rasi}
Nakshatra: {nakshatra}, {pada} | Lord: {nak_lord}
Lagna (Ascendant): {lagna} | Lord: {lagna_lord}

Planetary Positions:
{planets_str}

== PALM ANALYSIS ==
Heart Line: {heart['type']} — {heart['trait']}
Head Line:  {head['type']} — {head['trait']}
Life Line:  {life['type']} — {life['trait']}
Fate Line:  {fate['type']} — {fate['trait']}

== INSTRUCTIONS ==
Write a reading in EXACTLY this JSON structure. No preamble, no explanation, only valid JSON:

{{
  "core_personality": "3-4 sentences about their fundamental nature, inner drives, and how they present to the world. Weave Rasi + Lagna + Heart line together.",
  "love_life": "3-4 sentences about their emotional world, how they love, what they need in relationships, and what challenges they face in love. Use Heart line + Venus position + Rasi.",
  "marriage": "3-4 sentences about marriage timing, partner qualities, relationship stability, and what makes their union last. Reference Lagna lord and Heart line.",
  "career": "3-4 sentences about their professional strengths, ideal fields, path to success, and unique edge they bring to work. Use Head line + Fate line + planetary positions.",
  "present_phase": "3-4 sentences about what is happening in their life RIGHT NOW (2025-2026), current energy, current challenges, what to focus on. Make it feel immediate and real.",
  "future": "3-4 sentences about what lies ahead after 2026, major life themes, peak periods, and the arc of their destiny. End with something hopeful and specific.",
  "lucky": {{
    "numbers": [list of 3 lucky numbers as integers],
    "colors": [list of 2 lucky colors as strings],
    "days": [list of 2 lucky days as strings],
    "gemstone": "one recommended gemstone as a string"
  }}
}}

Tone: Confident, warm, specific. Never vague. Never generic. Speak directly to {name}. Make them feel seen."""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.75,
        max_tokens=1500,
    )

    raw = response.choices[0].message.content.strip()

    # Clean up any markdown fences
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()

    import json
    reading = json.loads(raw)
    return reading
