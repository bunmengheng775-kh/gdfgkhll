import asyncio
import logging
import os
import re
import socket
import subprocess
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import imageio_ffmpeg
import speech_recognition as sr
from dotenv import load_dotenv
from telegram import BotCommand, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

import db

load_dotenv(override=True)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TARGET_CHUNK_SECONDS = 40.0
MIN_CHUNK_SECONDS = 20.0
MAX_SINGLE_PASS_SECONDS = 50.0
MAX_WORKERS = 6
TELEGRAM_MAX_MESSAGE_LENGTH = 4000
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
_NON_KHMER_RE = re.compile(r"[^\u1780-\u17FF\u19E0-\u19FF\u200B-\u200D0-9\s.,!?«»]")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def _clean_khmer_only(text: str) -> str:
    """Keep only Khmer script, digits, basic punctuation, and whitespace."""
    cleaned = _NON_KHMER_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _transcribe_chunk(chunk_path: Path) -> str:
    """Transcribe a single WAV chunk in Khmer with one retry on network errors."""
    recognizer = sr.Recognizer()
    with sr.AudioFile(str(chunk_path)) as source:
        audio_data = recognizer.record(source)

    for attempt in range(2):
        try:
            raw = recognizer.recognize_google(audio_data, language="km-KH")
            return _clean_khmer_only(raw)
        except sr.UnknownValueError:
            return ""
        except sr.RequestError:
            if attempt == 0:
                time.sleep(0.5)
                continue
            raise
    return ""


def _detect_silence_midpoints(wav_path: Path) -> list[float]:
    """Detect silent pause midpoints (in seconds) using FFmpeg silencedetect."""
    proc = subprocess.run(
        [
            FFMPEG_EXE,
            "-i",
            str(wav_path),
            "-af",
            "silencedetect=noise=-32dB:d=0.3",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    midpoints: list[float] = []
    current_start: float | None = None
    for line in proc.stderr.splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            current_start = float(start_match.group(1))
            continue
        end_match = _SILENCE_END_RE.search(line)
        if end_match and current_start is not None:
            end_val = float(end_match.group(1))
            midpoints.append((current_start + end_val) / 2.0)
            current_start = None
    return midpoints


def _choose_split_points(duration: float, silences: list[float]) -> list[float]:
    """Pick split timestamps near silent pauses so words are not cut mid-syllable."""
    splits: list[float] = []
    last = 0.0
    while duration - last > MAX_SINGLE_PASS_SECONDS:
        target = last + TARGET_CHUNK_SECONDS
        low = last + MIN_CHUNK_SECONDS
        high = last + MAX_SINGLE_PASS_SECONDS
        candidates = [s for s in silences if low <= s <= high]
        split_at = min(candidates, key=lambda s: abs(s - target)) if candidates else target
        splits.append(split_at)
        last = split_at
    return splits


def _split_wav_at_points(wav_path: Path, split_points: list[float], out_dir: Path) -> list[Path]:
    """Slice a PCM WAV file at exact second boundaries in Python."""
    chunk_paths: list[Path] = []
    with wave.open(str(wav_path), "rb") as src:
        params = src.getparams()
        rate = src.getframerate()
        total_frames = src.getnframes()
        boundaries = [0] + [int(t * rate) for t in split_points] + [total_frames]

        for idx in range(len(boundaries) - 1):
            start_frame = boundaries[idx]
            end_frame = boundaries[idx + 1]
            if end_frame <= start_frame:
                continue
            src.setpos(start_frame)
            frames = src.readframes(end_frame - start_frame)
            chunk_path = out_dir / f"chunk_{idx:03d}.wav"
            with wave.open(str(chunk_path), "wb") as dst:
                dst.setparams(params)
                dst.writeframes(frames)
            chunk_paths.append(chunk_path)
    return chunk_paths


def convert_to_wav_and_transcribe_khmer(
    audio_bytes: bytes,
    suffix: str = ".ogg",
    on_progress=None,
) -> str:
    """Convert audio to 16 kHz mono WAV, split on silences if long, and transcribe."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        input_path = tmp_path / f"input{suffix}"
        full_wav = tmp_path / "full.wav"
        input_path.write_bytes(audio_bytes)

        subprocess.run(
            [
                FFMPEG_EXE,
                "-y",
                "-i",
                str(input_path),
                "-vn",
                "-af",
                "highpass=f=80",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(full_wav),
            ],
            capture_output=True,
            check=True,
        )

        with wave.open(str(full_wav), "rb") as wf:
            duration = wf.getnframes() / float(wf.getframerate() or 16000)

        if duration <= MAX_SINGLE_PASS_SECONDS:
            chunk_paths = [full_wav]
        else:
            silences = _detect_silence_midpoints(full_wav)
            split_points = _choose_split_points(duration, silences)
            chunk_paths = _split_wav_at_points(full_wav, split_points, tmp_path)

        if not chunk_paths:
            raise sr.UnknownValueError("No audio chunks produced")

        if len(chunk_paths) == 1:
            transcripts = [_transcribe_chunk(chunk_paths[0])]
        else:
            total = len(chunk_paths)
            results: list[str | None] = [None] * total
            next_contiguous = 0
            last_emit = 0.0

            with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, total)) as pool:
                futures = {
                    pool.submit(_transcribe_chunk, path): idx
                    for idx, path in enumerate(chunk_paths)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    results[idx] = future.result()
                    while next_contiguous < total and results[next_contiguous] is not None:
                        next_contiguous += 1

                    if on_progress and next_contiguous > 0 and next_contiguous < total:
                        now = time.monotonic()
                        if now - last_emit >= 1.2:
                            partial = " ".join(t for t in results[:next_contiguous] if t)
                            if partial:
                                on_progress(partial)
                                last_emit = now

            transcripts = [t or "" for t in results]

        non_empty = [t for t in transcripts if t]
        if not non_empty:
            raise sr.UnknownValueError("No speech detected in audio")

        return " ".join(non_empty)


PRO_WEBSITE_URL = os.getenv("PRO_WEBSITE_URL", "https://text-bot.bunmengheng775.workers.dev").rstrip("/")
OWNER_ID = int(os.getenv("OWNER_ID", "0") or 0)


def _buy_url(user) -> str:
    """Build PRO purchase URL with Telegram user ID and username pre-filled."""
    username = quote(user.username or "")
    return f"{PRO_WEBSITE_URL}/?user_id={user.id}&username={username}"


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a welcome message or claim a PRO order when /start <code> is issued."""
    if not update.message or not update.effective_user:
        return
    user = update.effective_user
    db.upsert_user(user.id, user.username, user.full_name)

    if context.args and context.args[0].upper().startswith("PRO-"):
        claimed = db.claim_order(context.args[0], user.id, user.username, user.full_name)
        if claimed:
            if claimed["status"] == "approved":
                exp = claimed.get("expires_at_formatted", "-")
                await update.message.reply_text(
                    "គណនី PRO របស់អ្នកត្រូវបានភ្ជាប់ និងបើកដំណើរការរួចរាល់ហើយ!\n"
                    f"ថ្ងៃផុតកំណត់៖ {exp}\n"
                    "ឥឡូវនេះអ្នកអាចផ្ញើសារសំឡេងវែងដោយគ្មានដែនកំណត់។"
                )
            else:
                await update.message.reply_text(
                    f"បានភ្ជាប់ការបញ្ជាទិញលេខ #{claimed['id']} ជាមួយគណនីរបស់អ្នករួចរាល់! "
                    "បូតនឹងផ្ញើសារជូនដំណឹងភ្លាមៗពេលអ្នកគ្រប់គ្រងអនុម័ត។"
                )
            return

    is_pro, pro_until = db.get_pro_status(user.id)
    plan_text = (
        f"គណនីរបស់អ្នក៖ PRO (ផុតកំណត់ថ្ងៃទី {db.format_kh_date(pro_until)})"
        if is_pro and pro_until
        else f"គណនីរបស់អ្នក៖ ឥតគិតថ្លៃ ({db.FREE_DAILY_LIMIT} ដង/ថ្ងៃ, អតិបរមា {db.FREE_MAX_DURATION_SECONDS} វិនាទី)"
    )
    await update.message.reply_text(
        "សួស្ដី! សូមផ្ញើសារជាសំឡេងជាភាសាខ្មែរមកខ្ញុំ ដើម្បីបំប្លែងទៅជាអក្សរខ្មែរ។\n\n"
        f"{plan_text}\n"
        f"លេខសម្គាល់ Telegram របស់អ្នក៖ {user.id}\n\n"
        "ពាក្យបញ្ជា៖\n"
        "/status - ពិនិត្យស្ថានភាពគណនី\n"
        "/id - មើលលេខសម្គាល់ Telegram"
    )


async def id_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply with the user's Telegram ID."""
    if not update.message or not update.effective_user:
        return
    await update.message.reply_text(f"លេខសម្គាល់ Telegram របស់អ្នកគឺ៖ {update.effective_user.id}")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply with the user's current Free or PRO status."""
    if not update.message or not update.effective_user:
        return
    user = update.effective_user
    db.upsert_user(user.id, user.username, user.full_name)
    is_pro, pro_until = db.get_pro_status(user.id)
    if is_pro and pro_until:
        await update.message.reply_text(
            f"អ្នកកំពុងប្រើគម្រោង PRO (គ្មានដែនកំណត់)\nផុតកំណត់ថ្ងៃទី៖ {db.format_kh_date(pro_until)}"
        )
    else:
        used = db.get_daily_usage(user.id)
        await update.message.reply_text(
            f"អ្នកកំពុងប្រើគម្រោងឥតគិតថ្លៃ\n"
            f"ប្រើថ្ងៃនេះ៖ {used}/{db.FREE_DAILY_LIMIT} ដង\n"
            f"ប្រវែងអតិបរមា៖ {db.FREE_MAX_DURATION_SECONDS} វិនាទី\n\n"
            f"ដំឡើងទៅ PRO៖ {_buy_url(user)}"
        )


async def buy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send the link to purchase PRO with user info pre-filled."""
    if not update.message or not update.effective_user:
        return
    user = update.effective_user
    db.upsert_user(user.id, user.username, user.full_name)
    await update.message.reply_text(
        "ដំឡើងគណនីទៅជា PRO ដើម្បីប្រើសារសំឡេងវែងដោយគ្មានដែនកំណត់!\n"
        f"លេខសម្គាល់របស់អ្នក៖ {user.id}\n\n"
        f"ចុចទីនេះដើម្បីទិញ PRO៖\n{_buy_url(user)}"
    )


async def addpro_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Allow the owner (OWNER_ID) to grant PRO to a user by Telegram ID: /addpro <user_id> [1m|3m|6m|1y]."""
    if not update.message or not update.effective_user:
        return
    if OWNER_ID <= 0 or update.effective_user.id != OWNER_ID:
        await update.message.reply_text("ពាក្យបញ្ជានេះសម្រាប់តែម្ចាស់បូត (Owner) ប៉ុណ្ណោះ។")
        return
    if not context.args:
        await update.message.reply_text("របៀបប្រើ៖ /addpro <user_id> [1m|3m|6m|1y]")
        return
    try:
        target_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User ID ត្រូវតែជាលេខ។")
        return
    plan_id = context.args[1].lower() if len(context.args) > 1 else "1m"
    if plan_id not in db.PLANS:
        await update.message.reply_text("គម្រោងត្រូវតែជា 1m, 3m, 6m ឬ 1y។")
        return

    res = db.grant_pro_direct(target_id, plan_id)
    await update.message.reply_text(
        f"បានបើក PRO ({db.PLANS[plan_id]['name_km']}) ឱ្យ User ID {target_id} រួចរាល់!\n"
        f"ផុតកំណត់ថ្ងៃទី៖ {res['expires_at_formatted']}"
    )


async def _transcribe_and_reply(
    message,
    tg_file_getter,
    suffix: str,
    kind_label_en: str,
    duration: int | None = None,
) -> None:
    """Download Telegram audio, transcribe it in Khmer, and reply with the text."""
    user = message.from_user
    if user:
        db.upsert_user(user.id, user.username, user.full_name)
        is_pro, _ = db.get_pro_status(user.id)
        if not is_pro:
            if duration and duration > db.FREE_MAX_DURATION_SECONDS:
                await message.reply_text(
                    f"គម្រោងឥតគិតថ្លៃគាំទ្រសំឡេងខ្លីជាង {db.FREE_MAX_DURATION_SECONDS} វិនាទី។\n"
                    f"សូមទិញគម្រោង PRO ដើម្បីផ្ញើសំឡេងវែង៖\n{_buy_url(user)}"
                )
                return
            if db.get_daily_usage(user.id) >= db.FREE_DAILY_LIMIT:
                await message.reply_text(
                    f"អ្នកបានប្រើអស់ចំនួន {db.FREE_DAILY_LIMIT} ដងសម្រាប់ថ្ងៃនេះហើយ។\n"
                    f"សូមទិញគម្រោង PRO ដើម្បីប្រើគ្មានដែនកំណត់៖\n{_buy_url(user)}"
                )
                return

    await message.chat.send_action(ChatAction.TYPING)
    status_msg = await message.reply_text("កំពុងបំប្លែងសំឡេងទៅជាអក្សរខ្មែរ...")

    try:
        tg_file = await tg_file_getter()
        audio_bytes = bytes(await tg_file.download_as_bytearray())

        loop = asyncio.get_running_loop()

        def emit_progress(partial_text: str) -> None:
            preview = partial_text[: TELEGRAM_MAX_MESSAGE_LENGTH - 10] + " ..."
            asyncio.run_coroutine_threadsafe(status_msg.edit_text(preview), loop)

        transcript = await asyncio.to_thread(
            convert_to_wav_and_transcribe_khmer,
            audio_bytes,
            suffix,
            emit_progress,
        )

        if len(transcript) <= TELEGRAM_MAX_MESSAGE_LENGTH:
            await status_msg.edit_text(transcript)
        else:
            remaining = transcript
            first = True
            while remaining:
                if len(remaining) <= TELEGRAM_MAX_MESSAGE_LENGTH:
                    part, remaining = remaining, ""
                else:
                    split_at = remaining.rfind(" ", 0, TELEGRAM_MAX_MESSAGE_LENGTH)
                    if split_at <= 0:
                        split_at = TELEGRAM_MAX_MESSAGE_LENGTH
                    part = remaining[:split_at].strip()
                    remaining = remaining[split_at:].strip()

                if first:
                    await status_msg.edit_text(part)
                    first = False
                else:
                    await message.reply_text(part)

        if user:
            db.record_usage(user.id)
    except BadRequest as exc:
        logger.warning("Telegram BadRequest for %s: %s", kind_label_en, exc)
        if "too big" in str(exc).lower():
            await status_msg.edit_text(
                "ឯកសារសំឡេងធំពេក (លើស ២០ MB)។ សូមផ្ញើឯកសារតូចជាងនេះ។"
            )
        else:
            await status_msg.edit_text(
                "មានបញ្ហាក្នុងការទាញយកសំឡេង។ សូមព្យាយាមម្ដងទៀត។"
            )
    except sr.UnknownValueError:
        await status_msg.edit_text(
            "មិនអាចស្គាល់សំឡេងជាភាសាខ្មែរបានទេ។ សូមព្យាយាមម្ដងទៀត។"
        )
    except sr.RequestError as exc:
        logger.error("Speech recognition request failed: %s", exc)
        await status_msg.edit_text(
            "មិនអាចភ្ជាប់ទៅសេវាកម្មបំប្លែងសំឡេងបានទេ។ សូមព្យាយាមម្ដងទៀត។"
        )
    except Exception:
        logger.exception("Failed to transcribe %s", kind_label_en)
        await status_msg.edit_text(
            "មានបញ្ហាក្នុងការបំប្លែងសំឡេង។ សូមព្យាយាមម្ដងទៀត។"
        )


SUPPORTED_AUDIO_SUFFIXES = {".ogg", ".oga", ".opus", ".mp3", ".wav", ".m4a", ".flac", ".aac"}


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Download a Telegram voice note and transcribe it from Khmer to text."""
    message = update.message
    if not message or not message.voice:
        return

    await _transcribe_and_reply(
        message=message,
        tg_file_getter=message.voice.get_file,
        suffix=".ogg",
        kind_label_en="voice message",
        duration=message.voice.duration,
    )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle uploaded audio files (.ogg, .mp3, .wav, .m4a, .flac)."""
    message = update.message
    if not message or not message.audio:
        return

    suffix = Path(message.audio.file_name or "audio.ogg").suffix.lower() or ".ogg"
    await _transcribe_and_reply(
        message=message,
        tg_file_getter=message.audio.get_file,
        suffix=suffix,
        kind_label_en="audio file",
        duration=message.audio.duration,
    )


async def handle_video_note(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle Telegram circular video notes and transcribe their Khmer audio."""
    message = update.message
    if not message or not message.video_note:
        return

    await _transcribe_and_reply(
        message=message,
        tg_file_getter=message.video_note.get_file,
        suffix=".mp4",
        kind_label_en="video note",
        duration=message.video_note.duration,
    )


async def handle_audio_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle audio files sent as documents."""
    message = update.message
    if not message or not message.document:
        return

    suffix = Path(message.document.file_name or "").suffix.lower()
    if suffix not in SUPPORTED_AUDIO_SUFFIXES:
        return

    await _transcribe_and_reply(
        message=message,
        tg_file_getter=message.document.get_file,
        suffix=suffix,
        kind_label_en="audio document",
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Guide users who send plain text to send a Khmer voice message instead."""
    if not update.message:
        return
    await update.message.reply_text(
        "សូមផ្ញើសារជាសំឡេងជាភាសាខ្មែរមកខ្ញុំ ដើម្បីបំប្លែងទៅជាអក្សរខ្មែរ។"
    )


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log unhandled Telegram update or network errors cleanly."""
    logger.error("Telegram bot error: %s", context.error)


def _acquire_single_instance_lock(port: int = 47891) -> socket.socket:
    """Bind a localhost port so two bot.py instances cannot conflict with Telegram polling."""
    lock_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        lock_sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        lock_sock.bind(("127.0.0.1", port))
    except OSError as exc:
        lock_sock.close()
        raise RuntimeError(
            "Bot is already running in another window. Close it before starting a new one."
        ) from exc
    return lock_sock


async def post_init(application: Application) -> None:
    """Register bot commands in Telegram's command menu (excluding /buy and /pro)."""
    await application.bot.set_my_commands(
        [
            BotCommand("start", "ចាប់ផ្តើមប្រើប្រាស់បូត"),
            BotCommand("status", "ពិនិត្យស្ថានភាពគណនី"),
            BotCommand("id", "មើលលេខសម្គាល់ Telegram"),
            BotCommand("help", "ជំនួយ និងការណែនាំ"),
        ]
    )


def build_application(token: str) -> Application:
    """Build and configure the Telegram Application (shared by polling and webhook)."""
    db.init_db()
    app = (
        Application.builder()
        .token(token)
        .concurrent_updates(True)
        .post_init(post_init)
        .build()
    )
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", start_command))
    app.add_handler(CommandHandler("id", id_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CommandHandler("buy", buy_command))
    app.add_handler(CommandHandler("pro", buy_command))
    app.add_handler(CommandHandler("addpro", addpro_command))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.AUDIO, handle_audio))
    app.add_handler(MessageHandler(filters.VIDEO_NOTE, handle_video_note))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_audio_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(handle_error)
    return app


def main() -> None:
    """Validate configuration and start the Telegram bot in polling mode."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "Missing TELEGRAM_BOT_TOKEN. Set it in your .env file or environment."
        )

    _lock = _acquire_single_instance_lock()
    app = build_application(token)

    logger.info("Khmer Voice-to-Text Telegram bot is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
