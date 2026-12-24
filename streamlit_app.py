"""Password-protected Claude chatbot with a private owner dashboard."""
import hmac
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import anthropic
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
DB = HERE / "usage.db"
MAX_HISTORY = 20       # messages sent to Claude each time
MAX_CHARS = 8000       # longest single message
MAX_ANSWER = 4000      # tokens
# US dollars per million tokens: (input, output). Check platform.claude.com for changes.
PRICES = {"claude-sonnet-5-6": (2, 10), "claude-opus-5-6": (4, 20)}

st.set_page_config(page_title="My Chatbot", page_icon="💬", layout="centered")
st.html("""<style>
[data-testid="stChatMessage"] :is(p, li, h1, h2, h3, h4),
[data-testid="stChatInput"] textarea { unicode-bidi: plaintext; text-align: start; }
</style>""")


def setting(name, default=""):
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return default


KEY = str(setting("CLAUDE_KEY")).strip()
CHAT_PASSWORD = str(setting("CHAT_PASSWORD")).strip()
ADMIN_PASSWORD = str(setting("ADMIN_PASSWORD")).strip()
MODEL = str(setting("CLAUDE_MODEL", "claude-sonnet-5-6")).strip()
BUDGET = float(setting("DAILY_BUDGET", 2))
ZONE = ZoneInfo(str(setting("TIMEZONE", "Africa/Tripoli")))

if (not KEY or min(len(CHAT_PASSWORD), len(ADMIN_PASSWORD)) < 8
        or CHAT_PASSWORD == ADMIN_PASSWORD):
    st.error("Setup is not finished. In the app's Secrets, add CLAUDE_KEY, plus CHAT_PASSWORD and "
             "ADMIN_PASSWORD. The passwords must be different and at least 8 characters each.")
    st.stop()


@st.cache_resource
def shared():
    """State shared by all visitors until the app restarts."""
    return {"lock": threading.Lock(), "failures": [], "open": True,
            "instructions": (HERE / "instructions.txt").read_text(encoding="utf-8").strip()}


def database():
    con = sqlite3.connect(DB, timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS usage "
                "(day TEXT, time TEXT, person TEXT, tokens_in INT, tokens_out INT, cost REAL)")
    return con


def record(person, tokens_in, tokens_out):
    price_in, price_out = PRICES.get(MODEL, (4, 20))
    cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    now = datetime.now(ZONE)
    with closing(database()) as con, con:
        con.execute("INSERT INTO usage VALUES (?,?,?,?,?,?)",
                    (now.date().isoformat(), now.strftime("%H:%M:%S"), person, tokens_in, tokens_out, cost))


def spent_today():
    with closing(database()) as con:
        return con.execute("SELECT COALESCE(SUM(cost), 0) FROM usage WHERE day = ?",
                           (datetime.now(ZONE).date().isoformat(),)).fetchone()[0]


def same(a, b):
    return hmac.compare_digest(a.encode(), b.encode())


def show(text):
    """Stop prices such as $5 from being drawn as math, except inside code."""
    parts = re.split(r"(```.*?(?:```|$)|`[^`\n]*`)", text, flags=re.S)
    return "".join(p if i % 2 else re.sub(r"(?<!\\)\$(?=\d)", r"\\$", p) for i, p in enumerate(parts))


def login():
    st.title("My Chatbot")
    with st.form("login"):
        name = st.text_input("Your name", max_chars=40)
        password = st.text_input("Password", type="password")
        entered = st.form_submit_button("Enter", type="primary")
    if not entered:
        return
    state, now = shared(), time.time()
    with state["lock"]:
        state["failures"] = [t for t in state["failures"] if now - t < 60]
        blocked = len(state["failures"]) >= 10
    if blocked:
        st.error("Too many wrong passwords. Wait a minute and try again.")
        return
    owner = same(password.strip(), ADMIN_PASSWORD)
    if not owner and not same(password.strip(), CHAT_PASSWORD):
        with state["lock"]:
            state["failures"].append(now)
        st.error("Wrong password.")
    elif not name.strip():
        st.error("Write your name first.")
    else:
        st.session_state.update(person=name.strip(), owner=owner, messages=[])
        st.rerun()


def answer(messages, box):
    """Stream one answer into box. Returns (text, note)."""
    client = anthropic.Anthropic(api_key=KEY, base_url=os.environ.get("CLAUDE_URL"), timeout=120, max_retries=1)
    recent = messages[-MAX_HISTORY:]
    while recent[0]["role"] != "user":
        recent = recent[1:]
    text, snapshot = "", None
    try:
        with client.messages.stream(model=MODEL, max_tokens=MAX_ANSWER,
                                    system=shared()["instructions"], messages=recent) as stream:
            for event in stream:
                snapshot = stream.current_message_snapshot
                if event.type == "text":
                    text += event.text
                    box.markdown(show(text) + " ▌")
    finally:
        if snapshot:  # also counts answers that were interrupted
            record(st.session_state.person, snapshot.usage.input_tokens,
                   max(snapshot.usage.output_tokens, len(text) // 3))
    if snapshot is None or snapshot.stop_reason is None:
        return "", "The answer was interrupted. Try again."
    if snapshot.stop_reason == "refusal":
        return "", "Claude declined to answer this message."
    if not text.strip():
        return "", "No answer arrived. Try a shorter question."
    if snapshot.stop_reason == "max_tokens":
        text += "\n\n*(The answer was cut because it was too long.)*"
    return text, ""


def chat():
    messages = st.session_state.messages
    st.title("My Chatbot")
    if not messages:
        st.chat_message("assistant").markdown("Hello! How can I help you?")
    for m in messages:
        st.chat_message(m["role"]).markdown(show(m["content"]))

    question = st.chat_input("Write a message", max_chars=MAX_CHARS)
    if not question or not question.strip():
        return
    if not shared()["open"]:
        st.warning("The chatbot is paused right now. Please come back later.")
        return
    if spent_today() >= BUDGET:
        st.warning("Today's usage limit has been reached. Please come back tomorrow.")
        return
    st.chat_message("user").markdown(show(question))
    problem = ""
    with st.chat_message("assistant"):
        box = st.empty()
        box.caption("Thinking…")
        try:
            text, problem = answer([*messages, {"role": "user", "content": question}], box)
        except anthropic.AuthenticationError:
            text, problem = "", "The API key was not accepted. The owner needs to check CLAUDE_KEY."
        except anthropic.NotFoundError:
            text, problem = "", "The model name was not found. The owner needs to check CLAUDE_MODEL."
        except anthropic.RateLimitError:
            text, problem = "", "Claude's usage limit was reached. Wait a moment and try again."
        except (anthropic.APIError, OSError) as err:
            print("Claude error:", repr(err))
            text, problem = "", "Claude could not answer. Try again in a moment."
        if problem:
            box.error(problem)
        else:
            box.markdown(show(text))
            messages += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]


def bars(data, column, title, number):
    st.subheader(title)
    st.altair_chart(
        alt.Chart(data).mark_bar(color="#2a78d6", cornerRadiusEnd=4, size=max(6, min(24, 420 // len(data))))
        .encode(x=alt.X("Day:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
                y=alt.Y(f"{column}:Q", title=None, axis=alt.Axis(format=number, tickCount=4, tickMinStep=1 if number == "d" else 0.001)),
                tooltip=["Day", alt.Tooltip(f"{column}:Q", format=number)])
        .properties(height=220), width="stretch")


def dashboard():
    st.title("Dashboard")
    state = shared()
    days = st.segmented_control("Period", [7, 30], default=7, format_func=lambda d: f"Last {d} days") or 7
    today = datetime.now(ZONE).date()
    with closing(database()) as con:
        everything = pd.read_sql("SELECT * FROM usage ORDER BY day, time", con)
    dates = [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
    data = everything[everything.day.isin(dates)]
    now = everything[everything.day == today.isoformat()]

    a, b, c, d = st.columns(4)
    a.metric("Messages today", len(now))
    b.metric("Cost today", f"\\${now.cost.sum():.2f}", help=f"Daily limit: \\${BUDGET:.2f}")
    c.metric(f"People, {days} days", data.person.nunique())
    d.metric(f"Cost, {days} days", f"\\${data.cost.sum():.2f}")
    used = min(now.cost.sum() / BUDGET, 1.0) if BUDGET > 0 else 1.0
    st.progress(float(used), text=f"{used:.0%} of today's \\${BUDGET:.2f} limit used")

    if data.empty:
        st.info("No messages in this period yet. Open Chat and send one to see it here.")
    else:
        daily = data.groupby("day").agg(Messages=("cost", "size"), Cost=("cost", "sum")).reindex(dates, fill_value=0)
        daily["Day"] = [datetime.fromisoformat(x).strftime("%m-%d") for x in dates]
        bars(daily, "Messages", "Messages per day", "d")
        bars(daily, "Cost", "Cost per day (US dollars)", "$.3f")
        st.subheader("By person")
        people = (data.groupby("person").agg(Messages=("cost", "size"), Cost=("cost", "sum"), Last=("day", "max"))
                  .sort_values("Messages", ascending=False).rename_axis("Name").reset_index())
        st.dataframe(people, hide_index=True, width="stretch", column_config={
            "Cost": st.column_config.NumberColumn(format="$%.3f"), "Last": "Last used"})
        st.download_button("Download all usage (CSV)", everything.to_csv(index=False).encode("utf-8-sig"),
                           "chatbot-usage.csv", "text/csv")
    st.caption("Costs are estimates. This page counts messages but does not save what people write. "
               "The history is erased when Streamlit restarts the app, so download it if you need to keep it.")

    st.subheader("Controls")
    state["open"] = st.toggle("Chatbot is open to users", value=state["open"])
    with st.form("instructions"):
        text = st.text_area("Instructions for the bot", state["instructions"], height=200)
        if st.form_submit_button("Save instructions"):
            if text.strip():
                state["instructions"] = text.strip()
                st.success("Saved. It applies from the next message.")
            else:
                st.error("The instructions cannot be empty.")
    st.caption("This change lasts until the app restarts. To make it permanent, edit instructions.txt on GitHub too.")


if "person" not in st.session_state:
    login()
    st.stop()

with st.sidebar:
    st.write(f"Hello, {st.session_state.person}")
    page = st.radio("Page", ["Chat", "Dashboard"]) if st.session_state.owner else "Chat"
    if st.button("New chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    if st.button("Log out", width="stretch"):
        st.session_state.clear()
        st.rerun()

if page == "Dashboard":
    dashboard()
else:
    chat()
