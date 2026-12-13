import os
import uuid
from urllib.parse import quote

from dotenv import load_dotenv
import streamlit.components.v1 as components

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Knowledge Intelligence Platform",
    page_icon="ÃƒÂ°Ã…Â¸Ã‚Â§Ã‚Â ",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

try:
    STREAMLIT_SECRETS = st.secrets
except Exception:
    STREAMLIT_SECRETS = {}

API_URL = STREAMLIT_SECRETS.get(
    "API_URL",
    os.getenv("API_URL", "http://127.0.0.1:8002")
).rstrip("/")

APP_VERSION = "3.2.0"

GOOGLE_CLIENT_ID = STREAMLIT_SECRETS.get(
    "GOOGLE_CLIENT_ID",
    os.getenv("GOOGLE_CLIENT_ID", "")
).strip()
GOOGLE_COMPONENT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "google_signin_component",
)
google_signin_component = components.declare_component(
    "google_signin_component",
    path=GOOGLE_COMPONENT_DIR,
)


# ============================================================
# 2. SESSION STATE
# ============================================================

DEFAULTS = {
    "access_token": None,
    "user": None,
    "navigation": "Dashboard",
    "chat_history": [],
    "questions_count": 0,
    "conversation_id": str(uuid.uuid4()),
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 3. PROFESSIONAL CSS
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --navy: #06152f;
        --navy-2: #0a2852;
        --blue: #1677e8;
        --cyan: #55d8f2;
        --ink: #102747;
        --muted: #71839d;
    }

    /* APP-WIDE: midnight blue aurora theme */
    .stApp {
        color: #edf6ff;
        background:
            radial-gradient(ellipse at 12% 8%, rgba(27, 126, 235, .38), transparent 34%),
            radial-gradient(ellipse at 88% 20%, rgba(24, 190, 222, .20), transparent 30%),
            radial-gradient(ellipse at 70% 95%, rgba(93, 73, 220, .20), transparent 32%),
            linear-gradient(135deg, #041126 0%, #071d3d 48%, #092b58 100%);
        background-attachment: fixed;
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main,
    .main .block-container {
        background: transparent !important;
    }
    .block-container {
        max-width: 1480px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stHeader"] {
        background: rgba(4, 17, 38, .35);
    }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #041126 0%, #092852 58%, #0b3970 100%);
        border-right: 1px solid rgba(120, 190, 255, .18);
    }
    [data-testid="stSidebar"] * { color: #eaf5ff !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255,255,255,.055);
        border: 1px solid rgba(160,205,255,.08);
        border-radius: 12px;
        padding: 9px 12px;
        margin: 5px 0;
        transition: .2s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(43, 145, 255, .22);
        border-color: rgba(120,200,255,.35);
    }

    /* LOGIN HERO */
    .login-hero {
        min-height: 640px;
        padding: 48px 42px;
        border-radius: 30px;
        color: #f5fbff;
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 82% 18%, rgba(66, 218, 255, .34), transparent 25%),
            radial-gradient(circle at 18% 88%, rgba(70, 104, 255, .38), transparent 34%),
            linear-gradient(145deg, rgba(8, 37, 79, .98), rgba(7, 82, 139, .92) 58%, rgba(18, 39, 105, .98));
        border: 1px solid rgba(180, 225, 255, .28);
        box-shadow: 0 30px 90px rgba(0, 0, 0, .34), inset 0 1px 0 rgba(255,255,255,.15);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .login-hero:after {
        content: "";
        position: absolute;
        width: 340px;
        height: 340px;
        right: -125px;
        top: -115px;
        border-radius: 50%;
        border: 1px solid rgba(160,230,255,.25);
        box-shadow: 0 0 0 28px rgba(160,230,255,.035), 0 0 0 58px rgba(160,230,255,.025);
        pointer-events: none;
    }
    .login-brand {
        color: #dff5ff;
        font-size: 15px;
        font-weight: 850;
        letter-spacing: 1.5px;
        margin-bottom: 76px;
        text-transform: uppercase;
    }
    .login-kicker {
        color: #77e5ff;
        text-transform: uppercase;
        letter-spacing: 2.2px;
        font-size: 11px;
        font-weight: 850;
        margin-bottom: 18px;
    }
    .login-headline {
        color: #fff;
        font-size: clamp(36px, 4.1vw, 58px);
        line-height: 1.08;
        font-weight: 900;
        letter-spacing: -2px;
        margin: 0 0 22px;
    }
    .login-headline span {
        background: linear-gradient(90deg, #69e8ff, #9dbdff 55%, #c7b5ff);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .login-description {
        color: #d2eaff;
        font-size: 15px;
        line-height: 1.8;
        max-width: 540px;
        margin-bottom: 30px;
    }
    .login-feature {
        color: #e5f5ff;
        font-size: 14px;
        margin: 13px 0;
        font-weight: 650;
    }

    /* LOGIN SIDE: luminous panel and legible controls */
    .login-card-title {
        color: #f6fbff;
        font-size: 34px;
        line-height: 1.15;
        font-weight: 850;
        letter-spacing: -1px;
        margin: 0 0 9px;
    }
    .login-card-subtitle {
        color: #c2d8f2;
        font-size: 14px;
        line-height: 1.7;
        margin-bottom: 20px;
    }
    .login-divider {
        text-align: center;
        color: #a8c3e2;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.7px;
        margin: 20px 0;
    }
    [data-testid="stTabs"] [role="tab"] {
        color: #d9eaff;
        font-weight: 700;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: #7de5ff;
    }
    [data-testid="stAlert"] {
        border-radius: 13px;
    }
    [data-testid="stForm"] {
        background: linear-gradient(145deg, rgba(255,255,255,.98), rgba(235,245,255,.97));
        border: 1px solid rgba(255,255,255,.72);
        border-radius: 20px;
        padding: 22px;
        box-shadow: 0 24px 65px rgba(0,0,0,.22);
    }
    [data-testid="stForm"] label,
    [data-testid="stForm"] p {
        color: #19385d !important;
        font-weight: 650;
    }
    [data-testid="stTextInput"] input {
        background: #f8fbff;
        color: #142b49;
        border: 1px solid #c7dbf3;
        border-radius: 11px;
        min-height: 46px;
    }
    [data-testid="stTextInput"] input:focus {
        border-color: #258be8;
        box-shadow: 0 0 0 3px rgba(37,139,232,.14);
    }

    /* DASHBOARD HERO + CARDS */
    .dashboard-hero {
        padding: 32px 34px;
        border-radius: 24px;
        color: white;
        background:
            radial-gradient(circle at 90% 12%, rgba(82, 224, 255, .32), transparent 25%),
            radial-gradient(circle at 12% 100%, rgba(93, 116, 255, .30), transparent 34%),
            linear-gradient(115deg, #08234a, #0d5795 68%, #087eaa);
        border: 1px solid rgba(160,220,255,.22);
        box-shadow: 0 20px 55px rgba(0,0,0,.23);
        margin-bottom: 25px;
    }
    .dashboard-hero h1 {
        color: white;
        font-size: 32px;
        font-weight: 850;
        margin: 0 0 8px;
    }
    .dashboard-hero p { color: #d9efff; font-size: 14px; margin: 0; }
    .dashboard-title, .section-heading {
        color: #f0f7ff;
        font-size: 21px;
        font-weight: 800;
    }
    .dashboard-subtitle { color: #bdd2ea; font-size: 14px; margin-bottom: 22px; }
    .metric-card {
        background: linear-gradient(145deg, rgba(255,255,255,.98), rgba(231,244,255,.96));
        padding: 22px;
        border-radius: 19px;
        border: 1px solid rgba(184,220,255,.8);
        box-shadow: 0 14px 35px rgba(0,0,0,.17);
        min-height: 130px;
    }
    .metric-label { color: #5d7593; font-size: 13px; font-weight: 700; }
    .metric-value { color: #102e54; font-size: 30px; font-weight: 900; margin-top: 8px; }
    .metric-note { color: #13865e; font-size: 12px; margin-top: 4px; }

    /* Consistent readable text and controls */
    .stMarkdown, .stText, .stCaption, .stMetric label { color: #e6f2ff; }
    .stCaption { color: #aec5df !important; }
    .stButton button, .stFormSubmitButton button {
        border-radius: 12px;
        font-weight: 750;
        min-height: 44px;
        border: 1px solid rgba(145,205,255,.25);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton button:hover, .stFormSubmitButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(20,120,220,.22);
    }
    .stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {
        color: white;
        background: linear-gradient(100deg, #087ee8, #2256c7 60%, #5847cf);
        border: 0;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255,255,255,.07);
        border: 1px solid rgba(160,205,255,.18);
        border-radius: 17px;
    }
    [data-testid="stFileUploader"] section {
        background: rgba(235,246,255,.96);
        border: 1px dashed #78b5ef;
        border-radius: 16px;
    }
    [data-testid="stFileUploader"] * { color: #18395e !important; }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: white;
        border-radius: 14px;
    }
    @media (max-width: 800px) {
        .login-hero { min-height: 390px; padding: 30px 25px; }
        .login-brand { margin-bottom: 38px; }
        .login-headline { font-size: 38px; }
        .block-container { padding-top: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# ============================================================
# 4. API AND AUTHENTICATION HELPERS
# ============================================================

def auth_headers():
    """Return the JWT Authorization header for protected endpoints."""
    token = st.session_state.get("access_token")
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def api_request(method, endpoint, **kwargs):
    """Send API requests with JWT and Vercel protection headers."""

    headers = kwargs.pop("headers", {})
    headers.update(auth_headers())

    bypass_token = STREAMLIT_SECRETS.get(
        "VERCEL_PROTECTION_BYPASS",
        os.getenv("VERCEL_PROTECTION_BYPASS", "")
    ).strip()

    if bypass_token:
        headers["x-vercel-protection-bypass"] = bypass_token

    kwargs["headers"] = headers
    kwargs.setdefault("timeout", 30)

    return requests.request(
        method,
        f"{API_URL}{endpoint}",
        **kwargs,
    )


def check_backend():
    try:
        response = api_request("GET", "/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False

def fetch_documents():
    try:
        response = api_request("GET", "/documents", timeout=15)
        if response.status_code == 200:
            return response.json().get("documents", []), None
        return [], response.text
    except requests.exceptions.RequestException as error:
        return [], str(error)


def fetch_analytics():
    try:
        response = api_request("GET", "/analytics", timeout=15)
        if response.status_code == 200:
            return response.json(), None
        return {}, response.text
    except requests.exceptions.RequestException as error:
        return {}, str(error)


def show_api_error(response, action):
    """Show the actual API error; a failed login is not an expired session."""
    if response.status_code == 401:
        if action == "Login":
            st.error("Login failed. Check your email address and password.")
        else:
            st.error(f"{action} was not authorized (HTTP 401). Please sign in again.")
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        if detail:
            st.caption(f"Backend detail: {detail}")
    elif response.status_code == 403:
        st.error(f"{action}: You do not have permission to perform this action.")
    else:
        st.error(f"{action} failed ({response.status_code}): {response.text}")


def metric_card(title, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def set_page(selected_page):
    # This function is used as a Streamlit button callback.
    st.session_state.navigation = selected_page
    st.session_state.main_navigation = selected_page


def logout():
    st.session_state.access_token = None
    st.session_state.user = None
    st.session_state.chat_history = []
    st.session_state.questions_count = 0
    st.session_state.conversation_id = str(uuid.uuid4())
    st.session_state.navigation = "Dashboard"
    st.session_state.google_credential_processed = None


def delete_document(document_name):
    try:
        encoded_name = quote(document_name, safe="")
        response = api_request(
            "DELETE",
            f"/documents/{encoded_name}",
            timeout=30,
        )
        if response.status_code == 200:
            st.success(f"{document_name} deleted successfully.")
            st.rerun()
        else:
            show_api_error(response, "Document deletion")
    except requests.exceptions.RequestException as error:
        st.error(f"Backend connection failed: {error}")


# ============================================================
# 5. LOGIN AND REGISTRATION SCREENS
# ============================================================

def authentication_screen():
    backend_online = check_backend()

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        st.markdown(
            """
            <div class="login-hero">
                <div class="login-brand">ÃƒÂ°Ã…Â¸Ã‚Â§Ã‚Â  &nbsp; AI KNOWLEDGE INTELLIGENCE</div>
                <div class="login-kicker">ÃƒÂ¢Ã…â€œÃ‚Â¦ Your AI-powered knowledge workspace</div>
                <div class="login-headline">Discover knowledge.<br><span>Unlock intelligence.</span></div>
                <div class="login-description">
                    Turn your documents into answers. Upload PDFs, explore information,
                    compare knowledge and get intelligent responses with AI.
                </div>
                <div class="login-feature">ÃƒÂ¢Ã¢â‚¬â€Ã‹â€  &nbsp; Intelligent document discovery</div>
                <div class="login-feature">ÃƒÂ¢Ã…â€œÃ‚Â§ &nbsp; AI-powered answers with source context</div>
                <div class="login-feature">ÃƒÂ¢Ã…â€™Ã‹Å“ &nbsp; Secure personal knowledge workspace</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.write("")
        st.write("")
        st.markdown(
            """
            <div style="padding: 12px 8px 4px 8px;">
                <div style="color:#7de5ff;font-size:11px;font-weight:850;letter-spacing:2px;margin-bottom:12px;">YOUR WORKSPACE</div>
                <div class="login-card-title">Welcome back</div>
                <div class="login-card-subtitle">
                    Sign in to your workspace and continue where you left off.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if backend_online:
            st.success("Secure connection available")
        else:
            st.error(
                "Backend is offline. Start FastAPI on port 8002, then refresh this page."
            )
            return

        login_tab, register_tab = st.tabs(["Sign in", "Create account"])

        with login_tab:
            if not GOOGLE_CLIENT_ID:
                st.info("Google Sign-In is not configured. Check GOOGLE_CLIENT_ID in .env.")
            else:
                google_credential = google_signin_component(
                    client_id=GOOGLE_CLIENT_ID,
                    key="google_signin_component",
                    default=None,
                )
                if google_credential and google_credential != st.session_state.get("google_credential_processed"):
                    st.session_state.google_credential_processed = google_credential
                    try:
                        google_response = api_request("POST", "/auth/google",
                            json={"credential": google_credential},
                            timeout=20,
                        )
                        if google_response.status_code == 200:
                            google_result = google_response.json()
                            google_access_token = google_result.get("access_token")
                            if not google_access_token:
                                st.error("Google sign-in response did not contain an access token.")
                            else:
                                verify_google_response = api_request("GET", "/auth/me",
                                    headers={"Authorization": f"Bearer {google_access_token}"},
                                    timeout=10,
                                )
                                if verify_google_response.status_code == 200:
                                    st.session_state.access_token = google_access_token
                                    st.session_state.user = verify_google_response.json()
                                    st.session_state.navigation = "Dashboard"
                                    st.session_state.conversation_id = str(uuid.uuid4())
                                    st.session_state.chat_history = []
                                    st.session_state.questions_count = 0
                                    st.success("Google sign-in successful.")
                                    st.rerun()
                                else:
                                    st.error(
                                        "Google sign-in session verification failed "
                                        f"(HTTP {verify_google_response.status_code})."
                                    )
                        else:
                            show_api_error(google_response, "Google sign-in")
                    except requests.exceptions.RequestException as error:
                        st.error(f"Could not complete Google sign-in: {error}")

            st.markdown(
                '<div class="login-divider">OR SIGN IN WITH EMAIL</div>',
                unsafe_allow_html=True,
            )
            with st.form("login_form"):
                email = st.text_input("Email address", placeholder="you@example.com")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                login_submitted = st.form_submit_button(
                    "Sign in  ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢",
                    type="primary",
                    use_container_width=True,
                )

            if login_submitted:
                if not email.strip() or not password:
                    st.warning("Enter your email address and password.")
                else:
                    try:
                        response = api_request("POST", "/auth/login",
                            json={"email": email.strip().lower(), "password": password},
                            timeout=20,
                        )
                        if response.status_code == 200:
                            result = response.json()
                            access_token = result.get("access_token")
                            if not access_token:
                                st.error("Login response did not contain an access token.")
                            else:
                                verify_response = api_request("GET", "/auth/me",
                                    headers={"Authorization": f"Bearer {access_token}"},
                                    timeout=10,
                                )
                                if verify_response.status_code == 200:
                                    st.session_state.access_token = access_token
                                    st.session_state.user = verify_response.json()
                                    st.session_state.navigation = "Dashboard"
                                    st.session_state.conversation_id = str(uuid.uuid4())
                                    st.session_state.chat_history = []
                                    st.session_state.questions_count = 0
                                    st.success("Login successful.")
                                    st.rerun()
                                else:
                                    st.error(
                                        "Login succeeded, but session verification failed "
                                        f"(HTTP {verify_response.status_code})."
                                    )
                        else:
                            show_api_error(response, "Login")
                    except requests.exceptions.RequestException as error:
                        st.error(f"Could not connect to the backend: {error}")

        with register_tab:
            st.markdown("### Create your account")
            st.caption("Create a secure account to start building your knowledge base.")
            with st.form("register_form"):
                full_name = st.text_input("Full name", placeholder="Your full name")
                new_email = st.text_input("Email address", key="register_email", placeholder="you@example.com")
                new_password = st.text_input(
                    "Password", type="password", key="register_password",
                    help="Use at least 8 characters.",
                )
                confirm_password = st.text_input("Confirm password", type="password")
                register_submitted = st.form_submit_button(
                    "Create account  ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢",
                    type="primary",
                    use_container_width=True,
                )

            if register_submitted:
                if not full_name.strip() or not new_email.strip():
                    st.warning("Complete all fields.")
                elif len(new_password) < 8:
                    st.warning("Password must contain at least 8 characters.")
                elif new_password != confirm_password:
                    st.warning("The passwords do not match.")
                else:
                    try:
                        response = api_request("POST", "/auth/register",
                            json={
                                "full_name": full_name.strip(),
                                "email": new_email.strip().lower(),
                                "password": new_password,
                            },
                            timeout=20,
                        )
                        if response.status_code in (200, 201):
                            st.success("Account created. Please sign in.")
                        else:
                            show_api_error(response, "Registration")
                    except requests.exceptions.RequestException as error:
                        st.error(f"Could not connect to the backend: {error}")

    st.markdown(
        '<div style="text-align:center;color:#a9c5e4;font-size:11px;padding:18px;">'
        'Protected access Ãƒâ€šÃ‚Â· AI-powered document intelligence Ãƒâ€šÃ‚Â· Secure workspace'
        '</div>',
        unsafe_allow_html=True,
    )



# ============================================================
# 6. REQUIRE LOGIN BEFORE SHOWING THE PLATFORM
# ============================================================

if not st.session_state.access_token:
    authentication_screen()
    st.stop()

# Verify the token and refresh the current user profile.
try:
    me_response = api_request("GET", "/auth/me", timeout=10)
    if me_response.status_code == 200:
        st.session_state.user = me_response.json()
    elif me_response.status_code == 401:
        logout()
        st.warning("Your session expired. Please sign in again.")
        st.rerun()
    else:
        show_api_error(me_response, "Loading user profile")
        st.stop()
except requests.exceptions.RequestException as error:
    st.error(f"Could not verify your login session: {error}")
    st.stop()


# ============================================================
# 7. LOAD USER-SPECIFIC DATA
# ============================================================

persistent_documents, documents_error = fetch_documents()
if documents_error is None:
    st.session_state.documents = [
        item.get("document_name", "")
        for item in persistent_documents
    ]
else:
    st.session_state.documents = []


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

backend_status = check_backend()
user = st.session_state.get("user") or {}

with st.sidebar:
    st.markdown(
        "<div style='font-size:19px;font-weight:850;color:white;'>ÃƒÂ°Ã…Â¸Ã‚Â§Ã‚Â  AI Knowledge</div>"
        "<div style='font-size:10px;letter-spacing:1.5px;color:#a9d8ff;font-weight:700;'>INTELLIGENCE PLATFORM</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown(f"**{user.get('full_name', 'User')}**")
    st.caption(user.get("email", ""))

    pages = [
        "Dashboard",
        "Documents",
        "AI Assistant",
        "Analytics",
        "Settings",
    ]

    if st.session_state.navigation not in pages:
        st.session_state.navigation = "Dashboard"

    page = st.radio(
        "MAIN MENU",
        pages,
        index=pages.index(st.session_state.navigation),
        key="main_navigation",
    )
    st.session_state.navigation = page

    st.divider()
    if backend_status:
        st.success("Backend Connected")
    else:
        st.error("Backend Offline")

    st.caption(f"Version {APP_VERSION}")
    st.caption("Powered by Google Gemini AI")

    if st.button("Log out", use_container_width=True):
        logout()
        st.rerun()


# ============================================================
# 9. DASHBOARD
# ============================================================

if page == "Dashboard":
    display_name = (user.get("full_name") or "there").split()[0]
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div style="font-size:12px;letter-spacing:1.6px;font-weight:800;color:#a9e7ff;">
                YOUR PERSONAL AI WORKSPACE
            </div>
            <h1>Welcome back, {display_name} ÃƒÂ°Ã…Â¸Ã¢â‚¬ËœÃ¢â‚¬Â¹</h1>
            <p>Your knowledge hub is ready. Upload documents, ask questions and discover insights.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Documents Uploaded", len(persistent_documents), "In your knowledge base")
    with col2:
        metric_card("Questions Asked", st.session_state.questions_count, "This session")
    with col3:
        metric_card("Chat Messages", len(st.session_state.chat_history), "Current conversation")
    with col4:
        metric_card("AI System", "Online" if backend_status else "Offline", "Backend connection")

    st.write("")
    action_col, recent_col = st.columns([1.05, 0.95], gap="large")

    with action_col:
        st.markdown('<div class="section-heading">Get started</div>', unsafe_allow_html=True)
        st.caption("Jump straight into the tools you use most.")
        st.button(
            "ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾  Manage documents",
            use_container_width=True,
            on_click=set_page,
            args=("Documents",),
        )
        st.button(
            "ÃƒÂ°Ã…Â¸Ã¢â‚¬â„¢Ã‚Â¬  Ask the AI assistant",
            use_container_width=True,
            on_click=set_page,
            args=("AI Assistant",),
        )
        st.button(
            "ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã…Â   View analytics",
            use_container_width=True,
            on_click=set_page,
            args=("Analytics",),
        )

    with recent_col:
        st.markdown('<div class="section-heading">Recent documents</div>', unsafe_allow_html=True)
        st.caption("Your personal knowledge collection.")
        if persistent_documents:
            for document in persistent_documents[:5]:
                doc_name = document.get("document_name", "Untitled document")
                chunks = document.get("total_chunks", document.get("chunks", ""))
                st.markdown(
                    f"""
                    <div style="background:white;border:1px solid #e3eaf4;border-radius:12px;
                                padding:12px 15px;margin:8px 0;">
                        <span style="font-size:18px;">ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾</span>
                        <span style="font-weight:650;color:#17345b;"> {doc_name}</span>
                        <div style="font-size:11px;color:#7b8ba1;margin-left:28px;">
                            {f"{chunks} text chunks" if chunks != "" else "Available in your knowledge base"}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No documents uploaded yet. Upload your first PDF to get started.")
            st.button(
                "Upload your first document",
                use_container_width=True,
                on_click=set_page,
                args=("Documents",),
            )

    st.write("")
    st.markdown('<div class="section-heading">What your platform can do</div>', unsafe_allow_html=True)
    capability_cols = st.columns(3)
    capabilities = [
        ("ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã…Â¡", "Understand documents", "Extract and organize information from your PDF files."),
        ("ÃƒÂ¢Ã…â€œÃ‚Â¨", "Ask questions with AI", "Get helpful answers grounded in your uploaded documents."),
        ("ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã‹â€ ", "Track your insights", "Review document activity and question analytics."),
    ]
    for col, (icon, title, description) in zip(capability_cols, capabilities):
        with col:
            st.markdown(
                f"""
                <div style="background:white;border:1px solid #e3eaf4;border-radius:15px;
                            padding:19px;min-height:140px;box-shadow:0 6px 18px rgba(15,35,70,.035);">
                    <div style="font-size:25px;">{icon}</div>
                    <div style="font-size:16px;font-weight:750;color:#102747;margin:9px 0 5px;">{title}</div>
                    <div style="font-size:13px;line-height:1.55;color:#718096;">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )



# ============================================================
# 10. DOCUMENT MANAGEMENT
# ============================================================

elif page == "Documents":
    st.title("ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ Document Intelligence")
    st.write("Upload PDF documents to build your personal knowledge base.")

    uploaded_files = st.file_uploader(
        "Select PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.success(f"{len(uploaded_files)} PDF file(s) selected.")
        with st.expander("View selected documents"):
            for uploaded_file in uploaded_files:
                st.write(f"ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ {uploaded_file.name}")

        if st.button("Upload and Process Documents", type="primary"):
            files_to_upload = [
                (
                    "files",
                    (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "application/pdf",
                    ),
                )
                for uploaded_file in uploaded_files
            ]

            try:
                with st.spinner("Processing your PDF documents..."):
                    response = api_request(
                        "POST",
                        "/upload-pdf",
                        files=files_to_upload,
                        timeout=600,
                    )

                if response.status_code == 200:
                    result = response.json()
                    st.success(result.get("message", "Upload completed."))

                    st.metric(
                        "Documents Processed",
                        result.get("documents_processed", 0),
                    )
                    st.subheader("Processing Results")

                    for item in result.get("results", []):
                        st.markdown(f"**ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ {item.get('filename', 'Document')}**")
                        chunks_created = item.get("chunks_created", 0)
                        if chunks_created > 0:
                            st.success(f"Successfully processed {chunks_created} chunks.")
                        else:
                            st.warning(item.get("message", "No chunks were created."))

                    st.rerun()
                else:
                    show_api_error(response, "Upload")
            except requests.exceptions.RequestException as error:
                st.error(f"Backend error: {error}")

    st.divider()
    st.subheader("ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã…Â¡ Your Uploaded Documents")

    refresh_col, count_col = st.columns([1, 3])
    with refresh_col:
        if st.button("ÃƒÂ°Ã…Â¸Ã¢â‚¬ÂÃ¢â‚¬Å¾ Refresh Documents"):
            st.rerun()
    with count_col:
        st.metric("Total Documents", len(persistent_documents))

    if documents_error:
        st.error(f"Unable to load documents: {documents_error}")
    elif persistent_documents:
        for index, document in enumerate(persistent_documents, start=1):
            document_name = document.get("document_name", "Unnamed document")
            total_chunks = document.get("total_chunks", 0)

            with st.container(border=True):
                name_col, chunk_col, delete_col = st.columns([5, 2, 1])
                with name_col:
                    st.markdown(f"**{index}. ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ {document_name}**")
                with chunk_col:
                    st.write(f"ÃƒÂ°Ã…Â¸Ã‚Â§Ã‚Â© {total_chunks} chunks")
                with delete_col:
                    if st.button(
                        "ÃƒÂ°Ã…Â¸Ã¢â‚¬â€Ã¢â‚¬ËœÃƒÂ¯Ã‚Â¸Ã‚Â",
                        key=f"delete_{index}_{document_name}",
                        help=f"Delete {document_name}",
                    ):
                        st.session_state[f"confirm_delete_{index}"] = True

                if st.session_state.get(f"confirm_delete_{index}", False):
                    st.warning(f"Are you sure you want to delete {document_name}?")
                    confirm_col, cancel_col = st.columns(2)
                    with confirm_col:
                        if st.button("Yes, Delete", key=f"confirm_{index}"):
                            st.session_state[f"confirm_delete_{index}"] = False
                            delete_document(document_name)
                    with cancel_col:
                        if st.button("Cancel", key=f"cancel_{index}"):
                            st.session_state[f"confirm_delete_{index}"] = False
                            st.rerun()
    else:
        st.info("No documents found. Upload a PDF to get started.")


# ============================================================
# 11. AI ASSISTANT - HYBRID RAG + CITATION VERIFICATION UI
# ============================================================

elif page == "AI Assistant":
    st.title("ÃƒÂ°Ã…Â¸Ã¢â‚¬â„¢Ã‚Â¬ AI Knowledge Assistant")
    st.write(
        "Ask questions and explore information from your uploaded PDFs. "
        "Answers can include retrieved sources, page references and claim-level evidence checks."
    )

    mode_label = st.selectbox(
        "Choose Answer Mode",
        ["Document-Based Answers", "AI Knowledge Answers"],
        key="answer_mode",
    )
    api_mode = "document" if mode_label == "Document-Based Answers" else "ai"

    def safe_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def display_citation_verification(verification):
        """Render claim-level verification returned by the backend.

        This function only displays backend verification results. It does not
        independently verify factual claims in the Streamlit frontend.
        """
        if not isinstance(verification, dict) or not verification:
            st.info("Citation verification information is unavailable.")
            return

        status = str(verification.get("verification_status", "not_evaluated"))
        grounding_score = safe_float(verification.get("grounding_score", 0))
        supported = verification.get("supported_claims", 0)
        partial = verification.get("partially_supported_claims", 0)
        unsupported = verification.get("unsupported_claims", 0)
        total = verification.get("total_claims", 0)

        status_display = {
            "supported_by_retrieved_text": "ÃƒÂ°Ã…Â¸Ã…Â¸Ã‚Â¢ Supported by retrieved text",
            "partially_verified": "ÃƒÂ°Ã…Â¸Ã…Â¸Ã‚Â¡ Partially verified",
            "needs_review": "ÃƒÂ°Ã…Â¸Ã¢â‚¬ÂÃ‚Â´ Needs review",
            "not_evaluated": "ÃƒÂ¢Ã…Â¡Ã‚Âª Not evaluated",
        }

        st.markdown("### ÃƒÂ°Ã…Â¸Ã¢â‚¬ÂºÃ‚Â¡ÃƒÂ¯Ã‚Â¸Ã‚Â Citation Verification")
        st.info(status_display.get(status, f"ÃƒÂ¢Ã…Â¡Ã‚Âª {status.replace('_', ' ').title()}"))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Grounding Score", f"{grounding_score:.1f}%")
        c2.metric("Supported", supported)
        c3.metric("Partially Supported", partial)
        c4.metric("Needs Review", unsupported)
        st.caption(f"Total claims evaluated: {total}")

        st.markdown("**Evidence overlap indicator**")
        st.progress(int(max(0, min(100, grounding_score))))

        claims = verification.get("claims", [])
        if isinstance(claims, list) and claims:
            st.markdown("#### Individual Claim Analysis")
            for index, claim_data in enumerate(claims, start=1):
                if not isinstance(claim_data, dict):
                    continue
                claim_text = str(claim_data.get("claim", "Unknown claim"))
                claim_status = str(claim_data.get("status", "insufficient_evidence"))
                claim_score = safe_float(claim_data.get("support_score", 0))
                icons = {
                    "supported": "ÃƒÂ°Ã…Â¸Ã…Â¸Ã‚Â¢",
                    "partially_supported": "ÃƒÂ°Ã…Â¸Ã…Â¸Ã‚Â¡",
                    "insufficient_evidence": "ÃƒÂ°Ã…Â¸Ã¢â‚¬ÂÃ‚Â´",
                }
                with st.expander(
                    f"{icons.get(claim_status, 'ÃƒÂ¢Ã…Â¡Ã‚Âª')} Claim {index}: {claim_text[:110]}",
                    expanded=False,
                ):
                    st.write(claim_text)
                    st.write(f"**Status:** {claim_status.replace('_', ' ').title()}")
                    st.write(f"**Evidence overlap:** {claim_score * 100:.2f}%")

                    evidence_items = claim_data.get("evidence", [])
                    if isinstance(evidence_items, list) and evidence_items:
                        st.markdown("**Supporting evidence references**")
                        for evidence in evidence_items:
                            if not isinstance(evidence, dict):
                                continue
                            doc_name = evidence.get("document_name", "Unknown document")
                            page_number = evidence.get("page_number")
                            matched_terms = evidence.get("matched_terms", [])
                            evidence_score = safe_float(evidence.get("support_score", 0))
                            page_label = f"Page {page_number}" if page_number is not None else "Page unavailable"
                            st.success(f"ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ {doc_name} ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â {page_label}")
                            if isinstance(matched_terms, list) and matched_terms:
                                st.caption("Matched terms: " + ", ".join(map(str, matched_terms)))
                            st.caption(f"Evidence overlap: {evidence_score * 100:.2f}%")
                    else:
                        st.warning("No sufficiently matching evidence was identified in the retrieved passages.")

        note = verification.get(
            "assessment_note",
            "Automated evidence matching is not a guarantee of factual accuracy.",
        )
        st.caption(f"ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¹ÃƒÂ¯Ã‚Â¸Ã‚Â {note}")
        st.caption(
            "Verification method: "
            + str(verification.get("verification_method", "Not available"))
        )

    # Restore existing conversation, including any saved verification details.
    for message in st.session_state.chat_history:
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            continue
        with st.chat_message(message["role"]):
            st.markdown(str(message.get("content", "")))
            saved_verification = message.get("citation_verification")
            if message["role"] == "assistant" and saved_verification:
                with st.expander("ÃƒÂ°Ã…Â¸Ã¢â‚¬ÂºÃ‚Â¡ÃƒÂ¯Ã‚Â¸Ã‚Â View Citation Verification", expanded=False):
                    display_citation_verification(saved_verification)

    question = st.chat_input("Ask your question here...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents and generating your answer..."):
                    response = api_request(
                        "POST",
                        "/ask",
                        json={
                            "question": question,
                            "mode": api_mode,
                            "conversation_id": st.session_state.conversation_id,
                        },
                        timeout=180,
                    )

                if response.status_code == 200:
                    result = response.json()
                    if not isinstance(result, dict):
                        raise ValueError("The backend returned an unexpected response format.")

                    answer = str(result.get("answer", "No answer was returned."))
                    st.markdown("### ÃƒÂ¢Ã…â€œÃ‚Â¨ AI Answer")
                    st.markdown(answer)

                    citation_verification = result.get("citation_verification", {})
                    if citation_verification:
                        display_citation_verification(citation_verification)
                    else:
                        st.warning(
                            "The backend did not return citation verification information. "
                            "Confirm that the citation-verifier backend changes are installed."
                        )

                    source_documents = result.get("source_documents", [])
                    if isinstance(source_documents, list) and source_documents:
                        st.markdown("### ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã…Â¡ Source Documents")
                        for document in source_documents:
                            st.success(f"ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ {document}")

                    source_pages = result.get("source_pages", [])
                    if isinstance(source_pages, list) and source_pages:
                        st.markdown("### ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬â€œ Source Page References")
                        for source in source_pages:
                            if not isinstance(source, dict):
                                continue
                            doc_name = source.get("document_name", "Unknown document")
                            page_number = source.get("page_number")
                            page_label = f"Page {page_number}" if page_number is not None else "Page unavailable"
                            st.info(f"ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã¢â‚¬Å¾ {doc_name} ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â {page_label}")
                    else:
                        st.caption("Page references are unavailable for the retrieved documents.")

                    source_chunks = result.get("source_chunks", [])
                    if isinstance(source_chunks, list) and source_chunks:
                        with st.expander("ÃƒÂ°Ã…Â¸Ã¢â‚¬ÂÃ‚Â View Retrieved Information", expanded=False):
                            for index, chunk in enumerate(source_chunks, start=1):
                                if isinstance(chunk, dict):
                                    doc_name = chunk.get("document_name", "Unknown document")
                                    chunk_text = chunk.get("text", "")
                                    page_number = chunk.get("page_number")
                                    page_label = f"Page {page_number}" if page_number is not None else "Page unavailable"
                                    st.markdown(f"**Source {index} ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â {doc_name} | {page_label}**")
                                    st.write(chunk_text)
                                else:
                                    st.markdown(f"**Source {index}**")
                                    st.write(chunk)
                                st.divider()

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "citation_verification": citation_verification,
                    })
                    st.session_state.questions_count += 1
                else:
                    show_api_error(response, "Question")
            except requests.exceptions.RequestException as error:
                st.error(f"Backend connection failed: {error}")
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Unexpected response format: {error}")

    st.divider()
    clear_col, new_chat_col = st.columns(2)
    with clear_col:
        if st.button("ÃƒÂ°Ã…Â¸Ã¢â‚¬â€Ã¢â‚¬ËœÃƒÂ¯Ã‚Â¸Ã‚Â Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    with new_chat_col:
        if st.button("ÃƒÂ¢Ã…Â¾Ã¢â‚¬Â¢ Start New Conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.conversation_id = str(uuid.uuid4())
            st.rerun()


# ============================================================
# 12. ANALYTICS
# ============================================================

elif page == "Analytics":
    st.title("ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã…Â  Platform Analytics")
    st.write("Insights into document processing and AI usage.")

    analytics, analytics_error = fetch_analytics()

    if analytics_error:
        show_message = (
            "Analytics could not be loaded. "
            "Check the backend and your account permissions."
        )
        st.error(show_message)
        st.caption(analytics_error)
    else:
        total_questions = analytics.get("total_questions", 0)
        ai_questions = analytics.get("ai_questions", 0)
        document_questions = analytics.get("document_questions", 0)
        total_uploads = analytics.get("total_uploads", 0)
        total_deletions = analytics.get("total_deletions", 0)
        total_chunks = sum(
            item.get("total_chunks", 0)
            for item in persistent_documents
        )

        st.subheader("Platform Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            metric_card("Total Documents", len(persistent_documents), "Currently stored")
        with col2:
            metric_card("Total Chunks", total_chunks, "Indexed text segments")
        with col3:
            metric_card("Questions Asked", total_questions, "Backend analytics")
        with col4:
            metric_card("Total Uploads", total_uploads, "Successful uploads")

        st.divider()
        st.subheader("Question Usage")
        mode_col1, mode_col2, mode_col3 = st.columns(3)
        mode_col1.metric("AI Knowledge Questions", ai_questions)
        mode_col2.metric("Document-Based Questions", document_questions)
        mode_col3.metric("Document Deletions", total_deletions)

        left_chart, right_chart = st.columns(2)
        with left_chart:
            mode_data = pd.DataFrame(
                {
                    "Answer Mode": ["AI Knowledge", "Document-Based"],
                    "Questions": [ai_questions, document_questions],
                }
            )
            mode_figure = px.bar(
                mode_data,
                x="Answer Mode",
                y="Questions",
                title="Questions by Answer Mode",
                text="Questions",
            )
            mode_figure.update_layout(
                xaxis_title="Answer Mode",
                yaxis_title="Number of Questions",
            )
            st.plotly_chart(mode_figure, use_container_width=True)

        with right_chart:
            daily_activity = analytics.get("daily_activity", {})
            if daily_activity:
                daily_data = pd.DataFrame(
                    list(daily_activity.items()),
                    columns=["Date", "Questions"],
                )
                daily_data["Date"] = pd.to_datetime(daily_data["Date"])
                daily_data = daily_data.sort_values("Date")
                daily_figure = px.line(
                    daily_data,
                    x="Date",
                    y="Questions",
                    title="Daily Question Activity",
                    markers=True,
                )
                st.plotly_chart(daily_figure, use_container_width=True)
            else:
                st.info("Daily question activity will appear after questions are submitted.")

        st.divider()
        st.subheader("ÃƒÂ°Ã…Â¸Ã¢â‚¬Å“Ã…Â¡ Most Referenced Documents")
        popular_documents = analytics.get("popular_documents", {})
        if popular_documents:
            popular_data = pd.DataFrame(
                list(popular_documents.items()),
                columns=["Document", "References"],
            ).sort_values("References", ascending=True)
            popular_figure = px.bar(
                popular_data,
                x="References",
                y="Document",
                orientation="h",
                title="Top Referenced Documents",
                text="References",
            )
            st.plotly_chart(popular_figure, use_container_width=True)
        else:
            st.info("Document reference statistics will appear after questions retrieve PDF content.")

        st.caption(
            "Analytics are retrieved from the backend. "
            "Confirm that the backend applies per-user filtering before "
            "using these figures in a multi-user deployment."
        )


# ============================================================
# 13. SETTINGS
# ============================================================

elif page == "Settings":
    st.title("ÃƒÂ¢Ã…Â¡Ã¢â€žÂ¢ÃƒÂ¯Ã‚Â¸Ã‚Â Platform Settings")

    st.subheader("Account Information")
    user = st.session_state.get("user") or {}
    st.write(f"**Name:** {user.get('full_name', 'Not available')}")
    st.write(f"**Email:** {user.get('email', 'Not available')}")
    st.write(f"**Role:** {user.get('role', 'user')}")

    st.divider()
    st.subheader("Change Password")

    with st.form("change_password_form"):
        current_password = st.text_input(
            "Current password",
            type="password",
        )
        new_password = st.text_input(
            "New password",
            type="password",
        )
        confirm_new_password = st.text_input(
            "Confirm new password",
            type="password",
        )
        change_submitted = st.form_submit_button(
            "Update Password",
            type="primary",
        )

    if change_submitted:
        if not current_password or not new_password:
            st.warning("Enter your current and new passwords.")
        elif len(new_password) < 8:
            st.warning("New password must contain at least 8 characters.")
        elif new_password != confirm_new_password:
            st.warning("The new passwords do not match.")
        else:
            try:
                response = api_request(
                    "POST",
                    "/auth/change-password",
                    json={
                        "current_password": current_password,
                        "new_password": new_password,
                    },
                    timeout=20,
                )
                if response.status_code == 200:
                    st.success("Password updated successfully. Please sign in again.")
                    logout()
                    st.rerun()
                else:
                    show_api_error(response, "Password update")
            except requests.exceptions.RequestException as error:
                st.error(f"Backend connection failed: {error}")

    st.divider()
    st.subheader("System Information")
    st.write("Application: AI Knowledge Intelligence Platform")
    st.write("Frontend: Streamlit")
    st.write("Backend: FastAPI")
    st.write("AI Provider: Google Gemini")
    st.write("Vector Database: FAISS")
    st.write("Embedding Model: all-MiniLM-L6-v2")
    st.write(f"Application Version: {APP_VERSION}")

    st.subheader("Backend Health")
    if check_backend():
        st.success("Backend is healthy and responding.")
    else:
        st.error("Backend is not responding.")
