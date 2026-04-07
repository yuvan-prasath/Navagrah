from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from geopy.geocoders import Nominatim
from astrology import calculate_chart
from palm import analyze_palm
from reading import generate_reading
from datetime import date as date_type
import os

app = FastAPI(
    title="Navagrah API",
    description="Navagrah — Vedic Birth Chart + Palm Reading Engine",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ── Request models ────────────────────────────────────────────────────────────

class FullReadingData(BaseModel):
    name:           str = Field(..., example="Yuvan")
    date_of_birth:  str = Field(..., example="1998-03-15", description="YYYY-MM-DD")
    time_of_birth:  str = Field(..., example="10:30",      description="HH:MM 24hr IST")
    place_of_birth: str = Field(..., example="Hosur, Tamil Nadu, India")
    gender:         str = Field(..., example="Male")
    image_base64:   str = Field(..., description="Base64 encoded palm image (JPG/PNG)")

class ChartOnlyData(BaseModel):
    name:           str = Field(..., example="Yuvan")
    date_of_birth:  str = Field(..., example="1998-03-15")
    time_of_birth:  str = Field(..., example="10:30")
    place_of_birth: str = Field(..., example="Hosur, Tamil Nadu, India")
    gender:         str = Field(..., example="Male")

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_coordinates(place: str) -> tuple[float, float]:
    geolocator = Nominatim(user_agent="navagrah_app")
    location   = geolocator.geocode(place)
    if not location:
        raise HTTPException(
            status_code=400,
            detail=f"Could not find coordinates for '{place}'."
        )
    return location.latitude, location.longitude

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {
        "app":     "Navagrah",
        "tagline": "Your Vedic Birth Chart, Powered by the Nine Planets.",
        "version": "1.0.0"
    }

@app.post("/api/chart")
def get_chart(data: ChartOnlyData):
    try:
        dob = date_type.fromisoformat(data.date_of_birth)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date. Use YYYY-MM-DD.")
    try:
        hour, minute = map(int, data.time_of_birth.split(":"))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid time. Use HH:MM.")

    lat, lon = get_coordinates(data.place_of_birth)
    chart = calculate_chart(dob.year, dob.month, dob.day, hour, minute, lat, lon)

    return {
        "name": data.name, "gender": data.gender,
        "vedic_profile": {
            "ayanamsa_system": "Lahiri",
            "rasi":      {"name": chart["rasi"],      "lord": chart["rasi_lord"], "degrees": chart["degrees_in_rasi"]},
            "nakshatra": {"name": chart["nakshatra"], "pada": chart["pada"],      "lord": chart["nakshatra_lord"]},
            "lagna":     {"name": chart["lagna"],     "lord": chart["lagna_lord"]},
            "planets":   chart["planets"]
        }
    }

@app.post("/api/reading")
def get_full_reading(data: FullReadingData):
    # 1. Parse inputs
    try:
        dob = date_type.fromisoformat(data.date_of_birth)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date. Use YYYY-MM-DD.")
    try:
        hour, minute = map(int, data.time_of_birth.split(":"))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid time. Use HH:MM.")

    # 2. Birth chart
    lat, lon = get_coordinates(data.place_of_birth)
    chart = calculate_chart(dob.year, dob.month, dob.day, hour, minute, lat, lon)

    vedic_profile = {
        "rasi":      {"name": chart["rasi"],      "lord": chart["rasi_lord"]},
        "nakshatra": {"name": chart["nakshatra"], "pada": chart["pada"], "lord": chart["nakshatra_lord"]},
        "lagna":     {"name": chart["lagna"],     "lord": chart["lagna_lord"]},
        "planets":   chart["planets"]
    }

    # 3. Palm analysis
    try:
        palm = analyze_palm(data.image_base64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 4. Groq reading
    try:
        reading = generate_reading(data.name, data.gender, vedic_profile, palm["lines"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reading generation failed: {str(e)}")

    return {
        "name":          data.name,
        "gender":        data.gender,
        "vedic_profile": vedic_profile,
        "palm_analysis": palm["lines"],
        "reading":       reading
    }
