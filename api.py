import os
import math
import uuid
import datetime as dt
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import OAuth2PasswordBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tools import geocode_location, plan_running_route, export_route_gpx
from db import (
    save_run, get_run_history, get_route, get_analytics, get_recent_route_coords,
    create_user, get_user_by_email, get_user_by_provider, get_user_by_id,
    save_refresh_token, get_refresh_token, revoke_refresh_token,
)
from agent import stream_agent
from auth import (
    create_access_token, create_refresh_token, refresh_token_expiry, verify_access_token,
    hash_password, verify_password, verify_google_token, verify_apple_token,
)

app = FastAPI(title="Stride AI", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

def get_current_user(token: str | None = Depends(oauth2_scheme)) -> str:
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user_id = verify_access_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user_id


def _token_response(user_id: str) -> dict:
    access = create_access_token(user_id)
    refresh = create_refresh_token()
    save_refresh_token(refresh, user_id, refresh_token_expiry())
    return {"access_token": access, "refresh_token": refresh, "token_type": "bearer"}


# ---------------------------------------------------------------------------
# Auth models
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=8)
    name: str | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class OAuthRequest(BaseModel):
    id_token: str


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str


# ---------------------------------------------------------------------------
# Auth endpoints
# ---------------------------------------------------------------------------

@app.post("/auth/register")
def register(req: RegisterRequest):
    if get_user_by_email(req.email):
        raise HTTPException(status_code=409, detail="Email already registered")
    user = create_user(
        id=str(uuid.uuid4()),
        email=req.email,
        name=req.name,
        provider="email",
        password_hash=hash_password(req.password),
    )
    return _token_response(user["id"])


@app.post("/auth/login")
def login(req: LoginRequest):
    user = get_user_by_email(req.email)
    if not user or not user.get("password_hash"):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return _token_response(user["id"])


@app.post("/auth/google")
def google_auth(req: OAuthRequest):
    try:
        info = verify_google_token(req.id_token)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))

    user = get_user_by_provider("google", info["sub"])
    if not user:
        user = create_user(
            id=str(uuid.uuid4()),
            email=info.get("email"),
            name=info.get("name"),
            provider="google",
            provider_sub=info["sub"],
        )
    return _token_response(user["id"])


@app.post("/auth/apple")
def apple_auth(req: OAuthRequest):
    try:
        info = verify_apple_token(req.id_token)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))

    user = get_user_by_provider("apple", info["sub"])
    if not user:
        # Apple only provides email on first sign-in; cache it at creation time
        user = create_user(
            id=str(uuid.uuid4()),
            email=info.get("email"),
            name=info.get("name"),
            provider="apple",
            provider_sub=info["sub"],
        )
    return _token_response(user["id"])


@app.post("/auth/refresh")
def refresh(req: RefreshRequest):
    row = get_refresh_token(req.refresh_token)
    if not row or row["revoked"]:
        raise HTTPException(status_code=401, detail="Invalid refresh token")
    if dt.datetime.fromisoformat(row["expires_at"]) < dt.datetime.utcnow():
        raise HTTPException(status_code=401, detail="Refresh token expired")
    return {"access_token": create_access_token(row["user_id"]), "token_type": "bearer"}


@app.post("/auth/logout")
def logout(req: LogoutRequest, user_id: str = Depends(get_current_user)):
    revoke_refresh_token(req.refresh_token)
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Novelty scoring helper
# ---------------------------------------------------------------------------

def _novelty_score(new_coords: list, past_runs: list[list], threshold_m: float = 40.0) -> int:
    if not past_runs or not new_coords:
        return 100
    past_pts: list[tuple[float, float]] = []
    for coords in past_runs:
        for c in coords[::5]:
            past_pts.append((c[1], c[0]))
    if not past_pts:
        return 100
    start_lat = new_coords[0][1]
    lat_deg = threshold_m / 111_000
    lon_deg = threshold_m / (111_000 * math.cos(math.radians(start_lat)))
    new_sample = new_coords[::5]
    novel = sum(
        1 for c in new_sample
        if not any(abs(c[1] - p[0]) <= lat_deg and abs(c[0] - p[1]) <= lon_deg for p in past_pts)
    )
    return round(novel / len(new_sample) * 100)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class RouteRequest(BaseModel):
    address: str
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


class StreamRequest(BaseModel):
    message: str
    history: list[dict] | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/routes/generate", response_model=RouteResponse)
def generate_route(req: RouteRequest, user_id: str = Depends(get_current_user)):
    geo = geocode_location(req.address)
    if geo["status"] == "error":
        raise HTTPException(status_code=422, detail=geo["message"])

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
    past = get_recent_route_coords(limit=20)
    novelty = _novelty_score(coords, past)

    save_run(
        title=f"{req.address} {req.distance_km}km",
        start_location=req.address,
        requested_km=req.distance_km,
        actual_km=route["total_distance_km"],
        elevation_m=route["elevation_gain_m"],
        route_id=route["route_id"],
        user_id=user_id,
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


@app.post("/routes/stream")
def stream_route(req: StreamRequest, user_id: str = Depends(get_current_user)):
    return StreamingResponse(
        stream_agent(req.message, req.history),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/routes/{route_id}/gpx")
def download_gpx(route_id: str, title: str = Query("Running Route"), user_id: str = Depends(get_current_user)):
    result = export_route_gpx(route_id=route_id, title=title)
    if result["status"] == "error":
        raise HTTPException(status_code=404, detail=result["message"])
    path = result["gpx_path"]
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="GPX file not found.")
    return FileResponse(path, media_type="application/gpx+xml", filename=os.path.basename(path))


@app.get("/routes/{route_id}")
def get_route_coords(route_id: str, user_id: str = Depends(get_current_user)):
    coords = get_route(route_id)
    if coords is None:
        raise HTTPException(status_code=404, detail="Route not found.")
    return {"route_id": route_id, "coordinates": coords}


# ---------------------------------------------------------------------------
# Run history
# ---------------------------------------------------------------------------

@app.get("/runs")
def list_runs(
    limit: int = Query(20, ge=1, le=100),
    location: str | None = None,
    user_id: str = Depends(get_current_user),
):
    return get_run_history(limit=limit, location=location, user_id=user_id)


@app.get("/runs/analytics")
def runs_analytics(user_id: str = Depends(get_current_user)):
    return get_analytics(user_id=user_id)


# ---------------------------------------------------------------------------
# Health / root (public)
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return FileResponse("static/index.html")
