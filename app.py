"""DermaCheck AI — Streamlit entry point.

Run locally:
    streamlit run app.py

The trained model is loaded once per server process and cached. The app never
trains, and never fabricates predictions when the model file is missing.
"""

from __future__ import annotations

import utils.clients
import utils.http_session
import utils.transport
import utils.session
import sys
from pathlib import Path
from typing import Optional, Tuple

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load local .env for development if python-dotenv is installed. In deployment,
# use the platform's secrets/environment configuration instead.
try:  # pragma: no cover - optional convenience
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001
    pass

from config import config  # noqa: E402
from src.app import ui  # noqa: E402
from src.app.inference_service import InferenceService, create_default_service  # noqa: E402

st.set_page_config(
    page_title="DermaCheck AI — Educational Skin Lesion Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.inject_css()


@st.cache_resource(show_spinner=False)
def load_inference_service() -> Tuple[Optional[InferenceService], Optional[str]]:
    """Load the frozen model once per process; return a clear error otherwise."""

    try:
        return create_default_service(), None
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        return None, str(exc)


def _apply_pending_navigation() -> None:
    pending = st.session_state.pop("pending_page", None)
    if pending in ui.PAGES:
        st.session_state["page"] = pending


def main() -> None:
    _apply_pending_navigation()
    has_result = st.session_state.get("last_analysis") is not None
    page = ui.render_sidebar(has_result)

    if page == "Home":
        ui.home_page()
    elif page == "Analyse Image":
        service, error = load_inference_service()
        ui.analyse_page(service, error)
    elif page == "Results":
        ui.results_page()
    elif page == "About the Project":
        ui.about_page()
    elif page == "How It Works":
        ui.how_it_works_page()
    elif page == "Safety & Privacy":
        ui.safety_page()
    else:  # pragma: no cover - defensive
        ui.home_page()

    ui.render_footer()


if __name__ == "__main__":
    main()
