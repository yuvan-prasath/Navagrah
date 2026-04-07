import swisseph as swe
from datetime import datetime

# Navagrah — Vedic Astrology Engine
# Ayanamsa: Lahiri | Planets: Navagraha (9 planets)
# Set Lahiri Ayanamsa globally
swe.set_sid_mode(swe.SIDM_LAHIRI)

# ── Constants ────────────────────────────────────────────────────────────────

RASI_NAMES = [
    "Mesha (Aries)", "Vrishabha (Taurus)", "Mithuna (Gemini)",
    "Kataka (Cancer)", "Simha (Leo)", "Kanya (Virgo)",
    "Tula (Libra)", "Vrishchika (Scorpio)", "Dhanus (Sagittarius)",
    "Makara (Capricorn)", "Kumbha (Aquarius)", "Meena (Pisces)"
]

NAKSHATRA_NAMES = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra",
    "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni",
    "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha",
    "Jyeshtha", "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana",
    "Dhanishtha", "Shatabhisha", "Purva Bhadrapada", "Uttara Bhadrapada", "Revati"
]

NAKSHATRA_PADAS = ["Pada 1", "Pada 2", "Pada 3", "Pada 4"]

PLANET_IDS = {
    "Sun":     swe.SUN,
    "Moon":    swe.MOON,
    "Mars":    swe.MARS,
    "Mercury": swe.MERCURY,
    "Jupiter": swe.JUPITER,
    "Venus":   swe.VENUS,
    "Saturn":  swe.SATURN,
    "Rahu":    swe.MEAN_NODE,   # North Node
}

PLANET_LORDS = {
    "Mesha (Aries)":          "Mars",
    "Vrishabha (Taurus)":     "Venus",
    "Mithuna (Gemini)":       "Mercury",
    "Kataka (Cancer)":        "Moon",
    "Simha (Leo)":            "Sun",
    "Kanya (Virgo)":          "Mercury",
    "Tula (Libra)":           "Venus",
    "Vrishchika (Scorpio)":   "Mars",
    "Dhanus (Sagittarius)":   "Jupiter",
    "Makara (Capricorn)":     "Saturn",
    "Kumbha (Aquarius)":      "Saturn",
    "Meena (Pisces)":         "Jupiter",
}

NAKSHATRA_LORDS = [
    "Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu",
    "Jupiter", "Saturn", "Mercury", "Ketu", "Venus", "Sun",
    "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury",
    "Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu",
    "Jupiter", "Saturn", "Mercury"
]

# ── Helpers ──────────────────────────────────────────────────────────────────

def _to_julian_day(year: int, month: int, day: int,
                   hour: int, minute: int, ist_offset: float = 5.5) -> float:
    """Convert IST datetime to Julian Day (UTC)."""
    ut = hour + minute / 60.0 - ist_offset
    # Handle day rollover
    if ut < 0:
        ut += 24.0
        day -= 1
    return swe.julday(year, month, day, ut)


def _longitude_to_rasi(lon: float) -> tuple[str, float]:
    """Return (rasi_name, degrees_within_rasi)."""
    lon = lon % 360
    idx = int(lon / 30)
    deg_in_rasi = lon - (idx * 30)
    return RASI_NAMES[idx], round(deg_in_rasi, 4)


def _longitude_to_nakshatra(lon: float) -> tuple[str, str, str]:
    """Return (nakshatra_name, pada, nakshatra_lord)."""
    lon = lon % 360
    nak_size = 360 / 27          # 13.333...°
    pada_size = nak_size / 4     # 3.333...°

    nak_idx  = int(lon / nak_size)
    pada_idx = int((lon % nak_size) / pada_size)

    return (
        NAKSHATRA_NAMES[nak_idx],
        NAKSHATRA_PADAS[pada_idx],
        NAKSHATRA_LORDS[nak_idx]
    )

# ── Main engine ──────────────────────────────────────────────────────────────

def calculate_chart(
    year: int, month: int, day: int,
    hour: int, minute: int,
    latitude: float, longitude: float
) -> dict:
    """
    Calculate full Vedic birth chart using Lahiri Ayanamsa.

    Returns a dict with:
        ayanamsa, rasi, nakshatra, pada, nakshatra_lord,
        lagna, lagna_lord, planets (dict of planet positions)
    """
    jd = _to_julian_day(year, month, day, hour, minute)
    ayanamsa = swe.get_ayanamsa(jd)

    # ── Moon → Rasi & Nakshatra ───────────────────────────────────────────
    moon_data = swe.calc_ut(jd, swe.MOON, swe.FLG_SIDEREAL)[0]
    moon_lon  = moon_data[0] % 360

    rasi, deg_in_rasi         = _longitude_to_rasi(moon_lon)
    nakshatra, pada, nak_lord = _longitude_to_nakshatra(moon_lon)

    # ── Lagna (Ascendant) ─────────────────────────────────────────────────
    houses = swe.houses(jd, latitude, longitude, b'W')
    asc_tropical   = houses[0][0]
    asc_sidereal   = (asc_tropical - ayanamsa) % 360
    lagna, _       = _longitude_to_rasi(asc_sidereal)
    lagna_lord     = PLANET_LORDS[lagna]

    # ── All planets ───────────────────────────────────────────────────────
    planets = {}
    for planet_name, planet_id in PLANET_IDS.items():
        p_data = swe.calc_ut(jd, planet_id, swe.FLG_SIDEREAL)[0]
        p_lon  = p_data[0] % 360
        # Ketu is always 180° opposite Rahu
        if planet_name == "Rahu":
            rahu_lon = p_lon
            ketu_lon = (rahu_lon + 180) % 360
            p_rasi, p_deg   = _longitude_to_rasi(p_lon)
            k_rasi, k_deg   = _longitude_to_rasi(ketu_lon)
            planets["Rahu"] = {"rasi": p_rasi, "degrees": round(p_lon, 2)}
            planets["Ketu"] = {"rasi": k_rasi, "degrees": round(ketu_lon, 2)}
            continue

        p_rasi, p_deg = _longitude_to_rasi(p_lon)
        planets[planet_name] = {
            "rasi":    p_rasi,
            "degrees": round(p_lon, 2)
        }

    return {
        "ayanamsa":        round(ayanamsa, 4),
        "rasi":            rasi,
        "degrees_in_rasi": round(deg_in_rasi, 2),
        "rasi_lord":       PLANET_LORDS[rasi],
        "nakshatra":       nakshatra,
        "pada":            pada,
        "nakshatra_lord":  nak_lord,
        "lagna":           lagna,
        "lagna_lord":      lagna_lord,
        "planets":         planets,
        "moon_longitude":  round(moon_lon, 4),
    }
