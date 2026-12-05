import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from telegram import Update

import bot
import web_server

load_dotenv(override=True)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
PRO_WEBSITE_URL = os.getenv(
    "PRO_WEBSITE_URL", "https://text-bot.bunmengheng775.workers.dev"
).rstrip("/")

tg_app = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize Telegram bot in serverless webhook mode on startup."""
    global tg_app
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN")

    tg_app = bot.build_application(TELEGRAM_BOT_TOKEN)
    await tg_app.initialize()
    await tg_app.start()

    if WEBHOOK_URL:
        await tg_app.bot.set_webhook(
            url=WEBHOOK_URL,
            secret_token=WEBHOOK_SECRET or None,
            allowed_updates=Update.ALL_TYPES,
        )
    try:
        yield
    finally:
        await tg_app.stop()
        await tg_app.shutdown()


app = FastAPI(title="Khmer Voice Bot (Serverless Webhook + PRO API)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        PRO_WEBSITE_URL,
        "https://text-bot.bunmengheng775.workers.dev",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "mode": "serverless-webhook"}


@app.post("/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
) -> dict:
    """Receive Telegram updates via serverless webhook."""
    if WEBHOOK_SECRET and x_telegram_bot_api_secret_token != WEBHOOK_SECRET:
        raise HTTPException(status_code=403, detail="Invalid webhook secret")
    if tg_app is None:
        raise HTTPException(status_code=503, detail="Bot not initialized")

    payload = await request.json()
    update = Update.de_json(payload, tg_app.bot)
    await tg_app.process_update(update)
    return {"ok": True}


# Reuse PRO Store & Admin API routes from web_server
app.include_router(web_server.app.router)
