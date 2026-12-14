"""
nearby_care.py
==============
Radius-filtered nearby hospital locator component and Haversine utilities
for ResQ_Ai. Uses browser geolocation + OpenStreetMap Overpass/Nominatim APIs
and guides users strictly within a nearby radius (zero Google Maps references).
"""

import math
from typing import List, Dict, Any

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers between two lat/lon points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def filter_nearby_facilities(
    user_lat: float,
    user_lon: float,
    candidates: List[Dict[str, Any]],
    radius_km: float = 5.0,
) -> List[Dict[str, Any]]:
    """
    Filters candidate hospital/clinic entries strictly within `radius_km` of
    (user_lat, user_lon) and returns them sorted nearest-first.
    """
    within_radius: List[Dict[str, Any]] = []
    for item in candidates:
        lat = item.get("lat")
        lon = item.get("lon")
        if lat is None or lon is None:
            continue
        dist = haversine_km(user_lat, user_lon, float(lat), float(lon))
        if dist <= radius_km:
            entry = dict(item)
            entry["distance_km"] = round(dist, 2)
            entry["directions_url"] = (
                f"https://www.openstreetmap.org/directions"
                f"?engine=fossgis_osrm_car&route={user_lat}%2C{user_lon}%3B{lat}%2C{lon}"
            )
            within_radius.append(entry)

    within_radius.sort(key=lambda x: x["distance_km"])
    return within_radius


def build_nearby_hospital_widget_html(radius_km: int = 5, auto_trigger: bool = True) -> str:
    """
    Returns an interactive HTML/JS component that reads the user's current
    browser GPS position, queries nearby hospitals strictly within `radius_km`
    via Overpass API, verifies distance <= radius_km using Haversine, and
    provides direct navigation guidance links to the nearest facility.
    Never references Google Maps.
    """
    radius_m = int(max(1, radius_km) * 1000)
    auto_js = "locateNearbyHospitals();" if auto_trigger else ""
    return f"""
<div id="nearby-care-box" style="font-family: system-ui, -apple-system, sans-serif; border: 1px solid #2d3748; border-radius: 12px; padding: 16px; background: #111827; color: #f3f4f6;">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
    <div>
      <div style="font-size:16px; font-weight:700;">🏥 Nearest Hospital Finder (Strict {radius_km} km Radius)</div>
      <div style="font-size:12px; color:#9ca3af;">Uses your current location to guide you strictly to a nearby hospital or clinic within {radius_km} km.</div>
    </div>
    <button id="locate-hospital-btn" onclick="locateNearbyHospitals()" style="background:#dc2626; color:#ffffff; border:none; border-radius:8px; padding:10px 16px; font-weight:600; cursor:pointer;">
      📍 Locate & Guide Within {radius_km} km
    </button>
  </div>
  <div id="nearby-status" style="font-size:13px; color:#fbbf24; margin-bottom:8px;">Ready to check your current location.</div>
  <div id="nearby-results"></div>
</div>
<script>
const RADIUS_KM = {radius_km};
const RADIUS_M = {radius_m};

function haversineKm(lat1, lon1, lat2, lon2) {{
  const toRad = d => (d * Math.PI) / 180.0;
  const R = 6371.0088;
  const dPhi = toRad(lat2 - lat1);
  const dLam = toRad(lon2 - lon1);
  const a = Math.sin(dPhi/2)**2 + Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLam/2)**2;
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}}

async function fetchNearbyWithinRadius(lat, lon) {{
  const statusEl = document.getElementById("nearby-status");
  const resultsEl = document.getElementById("nearby-results");
  statusEl.style.color = "#60a5fa";
  statusEl.textContent = "Searching for hospitals strictly within " + RADIUS_KM + " km of your current location...";
  const query = `[out:json][timeout:15];(node["amenity"~"hospital|clinic"](around:${{RADIUS_M}},${{lat}},${{lon}});way["amenity"~"hospital|clinic"](around:${{RADIUS_M}},${{lat}},${{lon}}););out center;`;
  try {{
    const resp = await fetch("https://overpass-api.de/api/interpreter", {{
      method: "POST",
      headers: {{ "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8" }},
      body: "data=" + encodeURIComponent(query)
    }});
    if (!resp.ok) throw new Error("Nearby service status " + resp.status);
    const data = await resp.json();
    const facilities = (data.elements || []).map(el => {{
      const elLat = el.lat !== undefined ? el.lat : (el.center ? el.center.lat : null);
      const elLon = el.lon !== undefined ? el.lon : (el.center ? el.center.lon : null);
      if (elLat === null || elLon === null) return null;
      const distKm = haversineKm(lat, lon, elLat, elLon);
      if (distKm > RADIUS_KM) return null;
      const name = (el.tags && (el.tags.name || el.tags["name:ta"] || el.tags["name:en"])) || "Nearby Medical Facility";
      const kind = (el.tags && el.tags.amenity) ? el.tags.amenity : "hospital";
      return {{ name, kind, lat: elLat, lon: elLon, distKm }};
    }}).filter(Boolean).sort((a, b) => a.distKm - b.distKm);

    if (facilities.length === 0) {{
      statusEl.style.color = "#fbbf24";
      statusEl.textContent = "No medical centers returned inside " + RADIUS_KM + " km from live map index. Use the nearby map view centered strictly on your position or contact local emergency services (108 / 112).";
      const localMapUrl = `https://www.openstreetmap.org/?mlat=${{lat}}&mlon=${{lon}}#map=15/${{lat}}/${{lon}}`;
      resultsEl.innerHTML = `<a href="${{localMapUrl}}" target="_blank" rel="noopener noreferrer" style="display:inline-block; background:#2563eb; color:#fff; padding:8px 14px; border-radius:8px; text-decoration:none; font-weight:600;">🧭 Open Nearby Area View</a>`;
      return;
    }}

    statusEl.style.color = "#34d399";
    statusEl.textContent = `Found ${{facilities.length}} nearby facility(ies) within ${{RADIUS_KM}} km. Closest match highlighted below:`;
    resultsEl.innerHTML = facilities.slice(0, 5).map((f, idx) => {{
      const routeUrl = `https://www.openstreetmap.org/directions?engine=fossgis_osrm_car&route=${{lat}}%2C${{lon}}%3B${{f.lat}}%2C${{f.lon}}`;
      const badge = idx === 0 ? "⭐ Nearest" : `#${{idx + 1}}`;
      return `
        <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; padding:10px 12px; margin-top:8px; border-radius:8px; background:#1f2937; border:1px solid #374151;">
          <div>
            <div style="font-weight:600; font-size:14px;">${{badge}} · ${{f.name}}</div>
            <div style="font-size:12px; color:#9ca3af;">Type: ${{f.kind}} • Distance: ${{f.distKm.toFixed(2)}} km</div>
          </div>
          <a href="${{routeUrl}}" target="_blank" rel="noopener noreferrer" style="background:#10b981; color:#052e16; padding:8px 12px; border-radius:6px; text-decoration:none; font-weight:700; white-space:nowrap;">
            🧭 Guide Me
          </a>
        </div>`;
    }}).join("");
  }} catch (err) {{
    statusEl.style.color = "#f87171";
    statusEl.textContent = "Unable to query nearby hospitals right now (" + err.message + "). Directing via local coordinates:";
    const fallbackUrl = `https://www.openstreetmap.org/?mlat=${{lat}}&mlon=${{lon}}#map=15/${{lat}}/${{lon}}`;
    resultsEl.innerHTML = `<a href="${{fallbackUrl}}" target="_blank" rel="noopener noreferrer" style="display:inline-block; background:#2563eb; color:#fff; padding:8px 14px; border-radius:8px; text-decoration:none; font-weight:600;">🧭 Guide to Nearby Location</a>`;
  }}
}}

function locateNearbyHospitals() {{
  const statusEl = document.getElementById("nearby-status");
  if (!navigator.geolocation) {{
    statusEl.style.color = "#f87171";
    statusEl.textContent = "Browser geolocation is not supported on this device. Please call local emergency care (108 / 112).";
    return;
  }}
  statusEl.style.color = "#60a5fa";
  statusEl.textContent = "Requesting your current device location...";
  navigator.geolocation.getCurrentPosition(
    pos => fetchNearbyWithinRadius(pos.coords.latitude, pos.coords.longitude),
    err => {{
      statusEl.style.color = "#f87171";
      statusEl.textContent = "Location permission needed to direct you within " + RADIUS_KM + " km (" + err.message + ").";
    }},
    {{ enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 }}
  );
}}

{auto_js}
</script>
"""
