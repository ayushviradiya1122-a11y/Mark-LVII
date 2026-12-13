PLUGIN = {
    "name": "telegram_remote",
    "description": "Control MARK LVII and receive remote results through a personal Telegram bot.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["status", "start", "stop", "restart"],
                "description": "Telegram connection operation",
            },
        },
        "required": ["action"],
    },
}

def test_connection(values: dict) -> tuple[bool, str]:
    token = str((values or {}).get("bot_token") or "").strip()
    if not token:
        return False, "Enter the token from @BotFather first."
    try:
        import httpx
        response = httpx.get(
            f"https://api.telegram.org/bot{token}/getMe",
            timeout=10.0,
        )
        if response.status_code == 401:
            return False, "Telegram rejected this token (HTTP 401). Copy the current token from @BotFather."
        response.raise_for_status()
        body = response.json()
        if not body.get("ok"):
            return False, "Telegram did not authenticate this bot. Check the BotFather token."
        bot = body.get("result") or {}
        username = str(bot.get("username") or "")
        authorized = str((values or {}).get("authorized_user_ids") or "").strip()
        if not authorized:
            suffix = " Next: message the bot, copy the user ID it replies with, and add that ID here."
        else:
            suffix = " Token is valid. Save and restart MARK LVII to begin polling."
        return True, f"Connected to @{username}.{suffix}" if username else f"Bot token is valid.{suffix}"
    except Exception as e:
        return False, f"Could not reach Telegram: {type(e).__name__}. Check internet, VPN, or firewall."


PLUGIN_SETTINGS = {
    "namespace": "telegram_remote",
    "title": "TELEGRAM REMOTE",
    "fields": [
        {"key": "bot_token", "label": "Bot token", "type": "password"},
        {"key": "authorized_user_ids", "label": "Authorized Telegram user IDs", "type": "text"},
        {"key": "authorized_chat_ids", "label": "Authorized chat IDs (optional)", "type": "text"},
    ],
    "action": {"label": "TEST BOT TOKEN", "run": test_connection},
}


def run(parameters: dict, player=None, session_memory=None) -> str:
    action = str((parameters or {}).get("action") or "status").strip().lower()
    from core import telegram

    remote = telegram.manager()
    if action == "status":
        status = remote.status() if remote else {
            "configured": False,
            "enabled": False,
            "running": False,
            "last_error": "",
        }
        return (
            "Telegram remote status: "
            f"{'running' if status['running'] else 'stopped'}; "
            f"configured={'yes' if status['configured'] else 'no'}; "
            f"enabled={'yes' if status['enabled'] else 'no'}"
            + (f"; error={status['last_error']}" if status["last_error"] else "")
        )
    if remote is None:
        return "Telegram remote control is not connected to the live session."
    if action == "start":
        return remote.start()
    if action == "stop":
        return remote.stop()
    if action == "restart":
        remote.stop()
        return remote.start()
    return "Unknown Telegram action."
