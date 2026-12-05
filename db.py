import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "bot_data.db"

PLANS = {
    "1m": {
        "id": "1m",
        "name_km": "១ ខែ (PRO)",
        "price_usd": 1.0,
        "days": 30,
        "bank_url": "https://acledabank.com.kh/acleda?payment_data=CgEOS8s6&key=khqr",
    },
    "3m": {
        "id": "3m",
        "name_km": "៣ ខែ (PRO)",
        "price_usd": 3.0,
        "days": 90,
        "bank_url": "https://acledabank.com.kh/acleda?payment_data=Nq4D6BXI&key=khqr",
    },
    "6m": {
        "id": "6m",
        "name_km": "៦ ខែ (PRO)",
        "price_usd": 5.0,
        "days": 180,
        "bank_url": "https://acledabank.com.kh/acleda?payment_data=6M4iQYt5&key=khqr",
    },
    "1y": {
        "id": "1y",
        "name_km": "១ ឆ្នាំ (PRO)",
        "price_usd": 10.0,
        "days": 365,
        "bank_url": "https://acledabank.com.kh/acleda?payment_data=oLhPmeI8&key=khqr",
    },
}

FREE_DAILY_LIMIT = 5
FREE_MAX_DURATION_SECONDS = 60


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create database tables if they do not exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                telegram_id INTEGER PRIMARY KEY,
                username TEXT,
                full_name TEXT,
                pro_until TEXT,
                daily_date TEXT,
                daily_count INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id INTEGER NOT NULL,
                username TEXT,
                plan_id TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                payment_method TEXT NOT NULL,
                payment_ref TEXT NOT NULL,
                claim_code TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                approved_at TEXT
            )
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(orders)").fetchall()}
        if "claim_code" not in cols:
            conn.execute("ALTER TABLE orders ADD COLUMN claim_code TEXT")


KH_TZ = timezone(timedelta(hours=7))


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def format_kh_date(iso_str: str | None) -> str:
    """Format an ISO timestamp as DD/MM/YYYY in Cambodia time (UTC+7)."""
    if not iso_str:
        return "-"
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(KH_TZ).strftime("%d/%m/%Y")


def upsert_user(telegram_id: int, username: str | None, full_name: str | None) -> None:
    """Insert or update Telegram user profile info."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO users (telegram_id, username, full_name)
            VALUES (?, ?, ?)
            ON CONFLICT(telegram_id) DO UPDATE SET
                username = excluded.username,
                full_name = excluded.full_name
            """,
            (telegram_id, username or "", full_name or ""),
        )


def get_pro_status(telegram_id: int) -> tuple[bool, str | None]:
    """Return (is_pro_active, pro_until_iso)."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT pro_until FROM users WHERE telegram_id = ?",
            (telegram_id,),
        ).fetchone()
    if not row or not row["pro_until"]:
        return False, None
    until = datetime.fromisoformat(row["pro_until"])
    if until > _now_utc():
        return True, row["pro_until"]
    return False, None


def get_daily_usage(telegram_id: int) -> int:
    """Return today's transcription count for a user."""
    today = _now_utc().date().isoformat()
    with _connect() as conn:
        row = conn.execute(
            "SELECT daily_date, daily_count FROM users WHERE telegram_id = ?",
            (telegram_id,),
        ).fetchone()
    if not row or row["daily_date"] != today:
        return 0
    return int(row["daily_count"] or 0)


def record_usage(telegram_id: int) -> int:
    """Increment today's transcription count and return the new count."""
    today = _now_utc().date().isoformat()
    with _connect() as conn:
        row = conn.execute(
            "SELECT daily_date, daily_count FROM users WHERE telegram_id = ?",
            (telegram_id,),
        ).fetchone()
        new_count = 1 if (not row or row["daily_date"] != today) else int(row["daily_count"] or 0) + 1
        conn.execute(
            """
            INSERT INTO users (telegram_id, daily_date, daily_count)
            VALUES (?, ?, ?)
            ON CONFLICT(telegram_id) DO UPDATE SET
                daily_date = excluded.daily_date,
                daily_count = excluded.daily_count
            """,
            (telegram_id, today, new_count),
        )
    return new_count


def create_order(
    telegram_id: int,
    username: str,
    plan_id: str,
    payment_method: str,
    payment_ref: str,
    claim_code: str = "",
) -> dict:
    """Create a pending PRO subscription order."""
    if plan_id not in PLANS:
        raise ValueError("Invalid plan_id")
    plan = PLANS[plan_id]
    now_iso = _now_utc().isoformat()
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO orders (telegram_id, username, plan_id, amount_usd, payment_method, payment_ref, claim_code, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (telegram_id, username, plan_id, plan["price_usd"], payment_method, payment_ref, claim_code, now_iso),
        )
        order_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    return dict(row)


def claim_order(
    claim_code: str,
    telegram_id: int,
    username: str | None,
    full_name: str | None,
) -> dict | None:
    """Link an order created on the website to the user's Telegram ID via /start <code>."""
    upsert_user(telegram_id, username, full_name)
    now = _now_utc()
    with _connect() as conn:
        order = conn.execute(
            "SELECT * FROM orders WHERE claim_code = ?",
            (claim_code.strip().upper(),),
        ).fetchone()
        if not order:
            return None

        if order["telegram_id"] == 0:
            conn.execute(
                "UPDATE orders SET telegram_id = ?, username = ? WHERE id = ?",
                (telegram_id, username or "", order["id"]),
            )
            if order["status"] == "approved":
                plan = PLANS.get(order["plan_id"])
                days = plan["days"] if plan else 30
                user = conn.execute(
                    "SELECT pro_until FROM users WHERE telegram_id = ?",
                    (telegram_id,),
                ).fetchone()
                base_time = now
                if user and user["pro_until"]:
                    existing_until = datetime.fromisoformat(user["pro_until"])
                    if existing_until > now:
                        base_time = existing_until
                new_until = (base_time + timedelta(days=days)).isoformat()
                conn.execute(
                    "UPDATE users SET pro_until = ? WHERE telegram_id = ?",
                    (new_until, telegram_id),
                )

        updated = conn.execute(
            """
            SELECT o.*, u.pro_until
            FROM orders o
            LEFT JOIN users u ON o.telegram_id = u.telegram_id
            WHERE o.id = ?
            """,
            (order["id"],),
        ).fetchone()
    item = dict(updated)
    item["expires_at_formatted"] = format_kh_date(item.get("pro_until"))
    return item


def list_orders(status: str | None = None) -> list[dict]:
    """List PRO orders with user expiration dates, newest first."""
    query = """
        SELECT o.*, u.pro_until
        FROM orders o
        LEFT JOIN users u ON o.telegram_id = u.telegram_id AND o.telegram_id > 0
    """
    with _connect() as conn:
        if status:
            rows = conn.execute(
                query + " WHERE o.status = ? ORDER BY o.id DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(query + " ORDER BY o.id DESC").fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["expires_at_formatted"] = format_kh_date(item.get("pro_until"))
        result.append(item)
    return result


def approve_order(order_id: int) -> dict | None:
    """Approve a pending order and activate/extend the user's PRO subscription."""
    now = _now_utc()
    with _connect() as conn:
        order = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        if not order:
            return None
        if order["status"] == "approved":
            return dict(order)

        plan = PLANS.get(order["plan_id"])
        days = plan["days"] if plan else 30

        user = conn.execute(
            "SELECT pro_until FROM users WHERE telegram_id = ?",
            (order["telegram_id"],),
        ).fetchone()
        base_time = now
        if user and user["pro_until"]:
            existing_until = datetime.fromisoformat(user["pro_until"])
            if existing_until > now:
                base_time = existing_until

        new_until = (base_time + timedelta(days=days)).isoformat()
        conn.execute(
            """
            INSERT INTO users (telegram_id, username, pro_until)
            VALUES (?, ?, ?)
            ON CONFLICT(telegram_id) DO UPDATE SET
                username = COALESCE(NULLIF(excluded.username, ''), users.username),
                pro_until = excluded.pro_until
            """,
            (order["telegram_id"], order["username"] or "", new_until),
        )
        conn.execute(
            "UPDATE orders SET status = 'approved', approved_at = ? WHERE id = ?",
            (now.isoformat(), order_id),
        )
        updated = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    item = dict(updated)
    item["pro_until"] = new_until
    item["expires_at_formatted"] = format_kh_date(new_until)
    return item


def reject_order(order_id: int) -> bool:
    """Mark an order as rejected."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE orders SET status = 'rejected' WHERE id = ? AND status = 'pending'",
            (order_id,),
        )
        return cur.rowcount > 0


def grant_pro_direct(telegram_id: int, plan_id: str = "1m") -> dict:
    """Directly grant or extend PRO for a Telegram user ID (owner/admin action)."""
    if plan_id not in PLANS:
        raise ValueError("Invalid plan_id")
    plan = PLANS[plan_id]
    now = _now_utc()
    now_iso = now.isoformat()
    with _connect() as conn:
        user = conn.execute(
            "SELECT pro_until, username FROM users WHERE telegram_id = ?",
            (telegram_id,),
        ).fetchone()
        base_time = now
        if user and user["pro_until"]:
            existing_until = datetime.fromisoformat(user["pro_until"])
            if existing_until > now:
                base_time = existing_until

        new_until = (base_time + timedelta(days=plan["days"])).isoformat()
        conn.execute(
            """
            INSERT INTO users (telegram_id, pro_until)
            VALUES (?, ?)
            ON CONFLICT(telegram_id) DO UPDATE SET
                pro_until = excluded.pro_until
            """,
            (telegram_id, new_until),
        )
        conn.execute(
            """
            INSERT INTO orders (telegram_id, username, plan_id, amount_usd, payment_method, payment_ref, claim_code, status, created_at, approved_at)
            VALUES (?, ?, ?, ?, 'OWNER', 'OWNER-GRANT', '', 'approved', ?, ?)
            """,
            (telegram_id, (user["username"] if user else "") or "", plan_id, plan["price_usd"], now_iso, now_iso),
        )
    return {
        "telegram_id": telegram_id,
        "plan_id": plan_id,
        "pro_until": new_until,
        "expires_at_formatted": format_kh_date(new_until),
    }
