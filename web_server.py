import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import db

load_dotenv(override=True)
db.init_db()

app = FastAPI(title="Khmer Voice-to-Text PRO Store")

WEB_DIR = Path(__file__).parent / "web"
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
BOT_USERNAME = os.getenv("TELEGRAM_BOT_USERNAME", "sound_tool_bot")


class OrderCreateRequest(BaseModel):
    telegram_id: int = Field(default=0, ge=0)
    username: str = Field(default="", max_length=64)
    plan_id: str = Field(..., pattern="^(1m|3m|6m|1y)$")
    payment_method: str = Field(default="KHQR", max_length=32)
    payment_ref: str = Field(default="", max_length=120)


class AdminGrantRequest(BaseModel):
    telegram_id: int = Field(..., gt=0)
    plan_id: str = Field(default="1m", pattern="^(1m|3m|6m|1y)$")


def _require_admin(password: str | None) -> None:
    if not password or password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="លេខសម្ងាត់ Admin មិនត្រឹមត្រូវទេ")


async def _notify_user_pro_activated(
    telegram_id: int,
    plan_name_km: str,
    expires_at: str = "",
) -> None:
    """Send a Telegram message to the user when their PRO plan is approved."""
    if not BOT_TOKEN:
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    exp_line = f"\nថ្ងៃផុតកំណត់៖ {expires_at}" if expires_at and expires_at != "-" else ""
    text = (
        f"ការទូទាត់របស់អ្នកត្រូវបានអនុម័តហើយ!\n"
        f"គម្រោង {plan_name_km} ត្រូវបានបើកដំណើរការសម្រាប់គណនីរបស់អ្នក។{exp_line}\n"
        f"ឥឡូវនេះអ្នកអាចផ្ញើសារសំឡេងវែងដោយគ្មានដែនកំណត់!"
    )
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(url, json={"chat_id": telegram_id, "text": text})
    except Exception:
        pass


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/admin")
async def serve_admin() -> FileResponse:
    return FileResponse(WEB_DIR / "admin.html")


@app.get("/qr/{plan_id}.jpg")
async def serve_plan_qr(plan_id: str) -> FileResponse:
    if plan_id not in db.PLANS:
        raise HTTPException(status_code=404, detail="Plan not found")
    path = WEB_DIR / "qr" / f"{plan_id}.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="QR image not found")
    return FileResponse(path)


@app.get("/logos/{filename}")
async def serve_logo(filename: str) -> FileResponse:
    if filename not in {"aba.jpg", "acleda.jpg", "khqr.jpg"}:
        raise HTTPException(status_code=404, detail="Logo not found")
    path = WEB_DIR / "logos" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Logo not found")
    return FileResponse(path)


@app.get("/api/config")
async def get_config() -> dict:
    return {
        "bot_username": BOT_USERNAME,
        "plans": list(db.PLANS.values()),
        "free_daily_limit": db.FREE_DAILY_LIMIT,
        "free_max_duration_seconds": db.FREE_MAX_DURATION_SECONDS,
    }


@app.get("/api/status/{telegram_id}")
async def get_user_status(telegram_id: int) -> dict:
    is_pro, pro_until = db.get_pro_status(telegram_id)
    daily_used = db.get_daily_usage(telegram_id)
    return {
        "telegram_id": telegram_id,
        "is_pro": is_pro,
        "pro_until": pro_until,
        "daily_used": daily_used,
        "free_daily_limit": db.FREE_DAILY_LIMIT,
    }


@app.post("/api/orders")
async def submit_order(payload: OrderCreateRequest) -> dict:
    import secrets
    from datetime import datetime, timezone

    claim_code = f"PRO-{secrets.token_hex(3).upper()}"
    ref = payload.payment_ref.strip()
    if not ref:
        ref = f"KHQR-{datetime.now(timezone.utc).strftime('%m%d%H%M%S')}"
    order = db.create_order(
        telegram_id=payload.telegram_id,
        username=payload.username.strip().lstrip("@"),
        plan_id=payload.plan_id,
        payment_method=payload.payment_method.strip() or "KHQR",
        payment_ref=ref,
        claim_code=claim_code,
    )
    order = db.approve_order(order["id"]) or order
    if order.get("telegram_id", 0) > 0:
        plan = db.PLANS.get(order["plan_id"], {})
        await _notify_user_pro_activated(
            order["telegram_id"],
            plan.get("name_km", "PRO"),
            order.get("expires_at_formatted", ""),
        )
    claim_url = f"https://t.me/{BOT_USERNAME}?start={claim_code}"
    return {"ok": True, "order": order, "claim_url": claim_url}


@app.get("/api/admin/orders")
async def admin_list_orders(
    status: str | None = None,
    x_admin_password: str | None = Header(default=None),
) -> dict:
    _require_admin(x_admin_password)
    return {"orders": db.list_orders(status=status)}


@app.post("/api/admin/grant")
async def admin_grant_pro(
    payload: AdminGrantRequest,
    x_admin_password: str | None = Header(default=None),
) -> dict:
    _require_admin(x_admin_password)
    result = db.grant_pro_direct(payload.telegram_id, payload.plan_id)
    plan = db.PLANS.get(payload.plan_id, {})
    await _notify_user_pro_activated(
        payload.telegram_id,
        plan.get("name_km", "PRO"),
        result["expires_at_formatted"],
    )
    return {"ok": True, "grant": result}


@app.post("/api/admin/orders/{order_id}/approve")
async def admin_approve_order(
    order_id: int,
    x_admin_password: str | None = Header(default=None),
) -> dict:
    _require_admin(x_admin_password)
    order = db.approve_order(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="រកមិនឃើញការបញ្ជាទិញនេះទេ")
    plan = db.PLANS.get(order["plan_id"], {})
    await _notify_user_pro_activated(order["telegram_id"], plan.get("name_km", "PRO"))
    return {"ok": True, "order": order}


@app.post("/api/admin/orders/{order_id}/reject")
async def admin_reject_order(
    order_id: int,
    x_admin_password: str | None = Header(default=None),
) -> dict:
    _require_admin(x_admin_password)
    ok = db.reject_order(order_id)
    if not ok:
        raise HTTPException(status_code=404, detail="មិនអាចបដិសេធការបញ្ជាទិញនេះបានទេ")
    return {"ok": True}
