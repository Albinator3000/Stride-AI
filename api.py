import os
import secrets
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tools import geocode_location, reverse_geocode_label, plan_running_route, export_route_gpx
from db import (
    ADMIN_OWNER, save_run, get_run_history, get_route, get_analytics,
    get_recent_route_coords, count_runs_today,
)
from agent import stream_agent

app = FastAPI(title="Stride AI", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------------------------------
# Access keys
# ---------------------------------------------------------------------------
# Every API call must send a key in the X-API-Key header, otherwise anyone who
# finds the URL could burn through the ORS free-tier quota. The page shell and
# static assets stay public so the home-screen app can load and ask for a key.
#
#   STRIDE_API_KEY     admin key (the app's owner): no daily cap, can view
#                      everyone's history/stats, can use the chat endpoint.
#   STRIDE_FAMILY_KEY  shared family key: its own history and novelty score,
#                      capped at FAMILY_DAILY_ROUTE_LIMIT routes per day.
#                      Delete or regenerate it on Render to cut access off
#                      without touching the admin key.
#
# With no STRIDE_API_KEY set (local dev), every request acts as the admin.

ADMIN_ROLE, MEMBER_ROLE = "admin", "member"
FAMILY_OWNER = "family"
FAMILY_DAILY_ROUTE_LIMIT = int(os.getenv("FAMILY_DAILY_ROUTE_LIMIT", "25"))

_KEYS: list[tuple[bytes, str, str]] = []  # (key, owner, role)
if os.getenv("STRIDE_API_KEY", "").strip():
    _KEYS.append((os.environ["STRIDE_API_KEY"].strip().encode(), ADMIN_OWNER, ADMIN_ROLE))
if os.getenv("STRIDE_FAMILY_KEY", "").strip():
    _KEYS.append((os.environ["STRIDE_FAMILY_KEY"].strip().encode(), FAMILY_OWNER, MEMBER_ROLE))

_PUBLIC_PATHS = {"/", "/health", "/manifest.webmanifest"}
_DAILY_LIMITS = {FAMILY_OWNER: FAMILY_DAILY_ROUTE_LIMIT}


def _identify(supplied: str) -> tuple[str, str] | None:
    """Return (owner, role) for a key. Checks every key so timing doesn't leak which matched."""
    match = None
    for key, owner, role in _KEYS:
        if secrets.compare_digest(supplied.encode(), key) and match is None:
            match = (owner, role)
    return match


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    path = request.url.path
    if not _KEYS:
        request.state.owner, request.state.role = ADMIN_OWNER, ADMIN_ROLE
        return await call_next(request)
    if request.method == "OPTIONS" or path in _PUBLIC_PATHS or path.startswith("/static/"):
        return await call_next(request)
    who = _identify(request.headers.get("x-api-key", ""))
    if who is None:
        return JSONResponse({"detail": "Missing or invalid API key"}, status_code=401)
    request.state.owner, request.state.role = who
    return await call_next(request)


def _scope_owner(request: Request, owner: str | None) -> str | None:
    """
    Whose runs to read. Members only ever see their own. The admin sees their
    own by default and may pass ?owner=family / ?owner=all.
    """
    if request.state.role != ADMIN_ROLE or not owner:
        return request.state.owner
    return None if owner == "all" else owner


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

import math


def _novelty_score(new_coords: list, past_runs: list[list], threshold_m: float = 40.0) -> int:
    """
    Return 0–100 indicating how much of the new route covers ground not run before.
    100 = entirely new. 0 = completely retracing past routes.
    Samples every 5th coordinate for speed; threshold_m is the proximity radius.
    """
    if not past_runs or not new_coords:
        return 100

    # Build a flat list of (lat, lon) from all past runs, sampled every 5 points
    past_pts: list[tuple[float, float]] = []
    for coords in past_runs:
        for c in coords[::5]:
            past_pts.append((c[1], c[0]))  # coords stored as [lon, lat]

    if not past_pts:
        return 100

    # Convert threshold to approximate degree delta at the start lat
    start_lat = new_coords[0][1]
    lat_deg = threshold_m / 111_000
    lon_deg = threshold_m / (111_000 * math.cos(math.radians(start_lat)))

    new_sample = new_coords[::5]
    novel = 0
    for c in new_sample:
        lat, lon = c[1], c[0]
        seen = any(
            abs(lat - p[0]) <= lat_deg and abs(lon - p[1]) <= lon_deg
            for p in past_pts
        )
        if not seen:
            novel += 1

    return round(novel / len(new_sample) * 100)


class RouteRequest(BaseModel):
    address: str = ""
    # Optional GPS start (e.g. "use my location" on the phone). Skips geocoding.
    lat: float | None = Field(None, ge=-90, le=90)
    lon: float | None = Field(None, ge=-180, le=180)
    distance_km: float = Field(..., gt=0, le=100)
    seed: int = Field(1, ge=1, le=8)
    route_type: str = Field("out_and_back", pattern="^(out_and_back|point_to_point)$")


class RouteResponse(BaseModel):
    route_id: str
    address: str
    route_type: str
    distance_km: float
    elevation_gain_m: float
    novelty_score: int
    coordinates: list[list[float]]
    steps: list[str]
    distance_warning: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/routes/generate", response_model=RouteResponse)
def generate_route(req: RouteRequest, request: Request):
    owner = request.state.owner
    limit = _DAILY_LIMITS.get(owner)
    if limit is not None and count_runs_today(owner) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Daily limit reached ({limit} routes). It resets at midnight.",
        )

    address = req.address.strip()
    if req.lat is not None and req.lon is not None:
        label = address or reverse_geocode_label(req.lat, req.lon)
        geo = {"status": "success", "lat": req.lat, "lon": req.lon, "display_name": label}
        address = label
    elif address:
        geo = geocode_location(address)
        if geo["status"] == "error":
            raise HTTPException(status_code=422, detail=geo["message"])
    else:
        raise HTTPException(status_code=422, detail="Enter a start location or use your current location.")

    route = plan_running_route(
        lat=geo["lat"],
        lon=geo["lon"],
        distance_km=req.distance_km,
        start_address=geo["display_name"],
        seed=req.seed,
        route_type=req.route_type,
    )
    if route["status"] == "error":
        raise HTTPException(status_code=422, detail=route["message"])

    coords = get_route(route["route_id"])
    past = get_recent_route_coords(limit=20, owner=owner)
    novelty = _novelty_score(coords, past)

    save_run(
        title=f"{address} {req.distance_km}km",
        start_location=address,
        requested_km=req.distance_km,
        actual_km=route["total_distance_km"],
        elevation_m=route["elevation_gain_m"],
        route_id=route["route_id"],
        owner=owner,
    )

    return RouteResponse(
        route_id=route["route_id"],
        address=geo["display_name"],
        route_type=route["route_type"],
        distance_km=route["total_distance_km"],
        elevation_gain_m=route["elevation_gain_m"],
        novelty_score=novelty,
        coordinates=coords,
        steps=route["steps"],
        distance_warning=route.get("distance_warning"),
    )


class StreamRequest(BaseModel):
    message: str
    history: list[dict] | None = None


@app.post("/routes/stream")
def stream_route(req: StreamRequest, request: Request):
    # The chat agent saves runs without an owner and isn't used by the phone
    # app, so keep it admin-only.
    if request.state.role != ADMIN_ROLE:
        raise HTTPException(status_code=403, detail="Not available with this key.")
    return StreamingResponse(
        stream_agent(req.message, req.history),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/routes/{route_id}/gpx")
def download_gpx(route_id: str, title: str = Query("Running Route")):
    result = export_route_gpx(route_id=route_id, title=title)
    if result["status"] == "error":
        raise HTTPException(status_code=404, detail=result["message"])
    path = result["gpx_path"]
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="GPX file not found.")
    return FileResponse(path, media_type="application/gpx+xml", filename=os.path.basename(path))


# ---------------------------------------------------------------------------
# Run history
# ---------------------------------------------------------------------------

@app.get("/runs")
def list_runs(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    location: str | None = None,
    owner: str | None = None,
):
    return get_run_history(limit=limit, location=location, owner=_scope_owner(request, owner))


@app.get("/runs/analytics")
def runs_analytics(request: Request, owner: str | None = None):
    return get_analytics(owner=_scope_owner(request, owner))


@app.get("/me")
def me(request: Request):
    """Which key this is, so the app can show admin-only controls."""
    owner, role = request.state.owner, request.state.role
    limit = _DAILY_LIMITS.get(owner)
    return {
        "owner": owner,
        "role": role,
        "daily_limit": limit,
        "routes_today": count_runs_today(owner) if limit is not None else None,
    }


@app.get("/routes/{route_id}")
def get_route_coords(route_id: str):
    coords = get_route(route_id)
    if coords is None:
        raise HTTPException(status_code=404, detail="Route not found.")
    return {"route_id": route_id, "coordinates": coords}


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse("static/manifest.webmanifest", media_type="application/manifest+json")
