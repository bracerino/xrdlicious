"""Short feedback questionnaire, opened from the header and e-mailed via Gmail SMTP.

Credentials are read from st.secrets (never from the repository):

    [email]
    sender = "sender@gmail.com"          # Gmail account owning the App Password
    app_password = "xxxx xxxx xxxx xxxx"  # Google Account -> App passwords
    recipient = "inbox@example.com"       # where responses are delivered

Locally they live in .streamlit/secrets.toml (git-ignored); on Streamlit
Community Cloud in the app's Settings -> Secrets.
"""

import re
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

import streamlit as st

USAGE_OPTIONS = [
    "Calculating powder XRD/ND diffractograms",
    "Structure visualization",
    "Searching in crystal structure databases",
    "Calculation of (P)RDF",
    "File format and data format conversion",
    "Fitting lattice parameters",
    "Calculation of equivalent planes",
    "Interactive data plot",
]

MAX_SHORT = 200
MAX_TEXT = 3000
OPTIONAL = ":orange-badge[optional]"
REQUIRED_KEYS = ("sender", "app_password", "recipient")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _email_config_problem():
    """Why the e-mail secrets are unusable (names only, never values), or None."""
    try:
        top_level = list(st.secrets.keys())
    except Exception as exc:
        return ("no secrets were found for this app, or the Secrets box contains a "
                f"syntax error ({type(exc).__name__})")
    if "email" not in top_level:
        found = ", ".join(top_level) if top_level else "none"
        return f"no [email] section found (top-level entries found: {found})"
    cfg = st.secrets["email"]
    if not hasattr(cfg, "get"):
        return "'email' is not a section: start the block with the line [email]"
    missing = [k for k in REQUIRED_KEYS if not cfg.get(k)]
    if missing:
        return "missing or empty in [email]: " + ", ".join(missing)
    return None


def _send(answers: dict, reply_to: str | None):
    cfg = st.secrets["email"]
    msg = EmailMessage()
    msg["Subject"] = "XRDlicious feedback: " + (answers.get("Name") or "anonymous")
    msg["From"] = cfg["sender"]
    msg["To"] = cfg["recipient"]
    if reply_to:
        msg["Reply-To"] = reply_to
    body = "\n".join(f"{k}:\n  {v or '-'}\n" for k, v in answers.items())
    msg.set_content(body)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
        server.login(cfg["sender"], cfg["app_password"])
        server.send_message(msg)


@st.dialog("🙏 Quick usage survey", width="medium")
def _feedback_dialog():
    if st.session_state.get("feedback_sent"):
        st.success("Thank you, your feedback was already sent! 🙏")
        return

    st.markdown(
        "Your feedback **will help us a lot** to learn who uses XRDlicious "
        "and how to improve it. 🙏"
    )

    name_col, email_col = st.columns(2)
    with name_col:
        name = st.text_input("Name *", max_chars=MAX_SHORT, key="fb_name")
    with email_col:
        email = st.text_input(f"E-mail {OPTIONAL}", max_chars=MAX_SHORT, key="fb_email")
    institution = st.text_input("Institution *", max_chars=MAX_SHORT, key="fb_institution")
    st.html(_CHECKBOX_CSS)
    st.markdown("**What do you use the app for?** (select all that apply)")
    usage = []
    use_cols = st.columns(2)
    for i, option in enumerate(USAGE_OPTIONS):
        with use_cols[i % 2]:
            if st.checkbox(option, value=(i == 0), key=f"fb_use_{i}"):
                usage.append(option)
    other = st.text_area(
        f"Other uses, comments, ideas or feature requests {OPTIONAL}",
        max_chars=MAX_TEXT,
        key="fb_comments",
    )

    if st.button("Send", type="primary", width="stretch"):
        email = email.strip()
        if not name.strip() or not institution.strip():
            st.warning("Please fill in your name and institution.")
            return
        if not usage and not other.strip():
            st.warning("Please select at least one use, or describe how you use the app.")
            return
        if email and not EMAIL_RE.match(email):
            st.warning("The e-mail address does not look valid.")
            return
        problem = _email_config_problem()
        if problem:
            st.error(f"Feedback sending is not configured on this installation: {problem}.")
            return

        answers = {
            "Name": name.strip(),
            "Institution": institution.strip(),
            "Uses": "; ".join(usage),
            "Other uses / comments": other.strip(),
            "E-mail": email,
            "Submitted (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        }
        try:
            with st.spinner("Sending..."):
                _send(answers, reply_to=email or None)
        except Exception:
            st.error("Sorry, sending failed. Please try again later.")
            return
        st.session_state.feedback_sent = True
        st.success("Thank you for your feedback! 🙏")


# Checked usage boxes turn green. Streamlit draws the check-mark <svg> inside
# the box only while it is checked, so ":has(> svg)" matches checked boxes only.
_CHECKBOX_CSS = """
<style>
[class*="st-key-fb_use_"] div:has(> svg) {
    background-color: #16a34a !important;
    border-color: #16a34a !important;
}
[class*="st-key-fb_use_"] div:has(> svg) svg {
    stroke: #ffffff !important;
}
[class*="st-key-fb_use_"]:has(svg) [data-testid="stWidgetLabel"] p {
    color: #15803d !important;
    font-weight: 600 !important;
}
</style>
"""

_BUTTON_CSS = """
<style>
.st-key-__KEY__ {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
}
.st-key-__KEY__::before {
    content: "It will help us keep improving it.";
    display: block;
    font-size: 0.85rem;
    font-style: italic;
    color: #9ca3af;
    line-height: 1.3;
    margin-bottom: 3px;
    white-space: nowrap;
}
.st-key-__KEY__ button {
    background: linear-gradient(135deg, #b8394b, #9e2a3a) !important;
    border: 1px solid #d4d4d8 !important;
    color: #ffffff !important;
    border-radius: 999px !important;
    padding: 0.3rem 0.95rem !important;
    min-height: 0 !important;
}
.st-key-__KEY__ button:hover {
    background: linear-gradient(135deg, #9e2a3a, #7a1f2c) !important;
}
.st-key-__KEY__ button p {
    font-size: 0.92rem !important;
    font-weight: 600 !important;
}
</style>
"""


def render_feedback_button(key: str = "open_feedback"):
    sent = st.session_state.get("feedback_sent")
    with st.container(width="content", gap=None, horizontal_alignment="center"):
        if not sent:
            st.html(_BUTTON_CSS.replace("__KEY__", key))
        label = "✅ Thank you!" if sent else "🙏 Quick usage survey"
        if st.button(label, key=key, type="primary"):
            _feedback_dialog()
