"""Streamlit dashboard.

Start the API first, then run::

    streamlit run src/hybrid_recsys/ui/dashboard/app.py

The API address and optional key come from ``HYBRID_RECSYS_API_BASE_URL`` and
``HYBRID_RECSYS_API_KEY`` (or a ``.env`` file).
"""

from __future__ import annotations

import streamlit as st

from hybrid_recsys.config import get_settings
from hybrid_recsys.ui.dashboard.client import ApiClient, ApiConnectionError, ApiError

PAGES = ("Recommendations", "Add Opportunity", "Add User", "Record Interaction")
OPPORTUNITY_TYPES = ("", "job", "internship", "course", "grant", "event", "freelance")
EVENT_TYPES = ("view", "click", "save", "apply", "implicit")
RELOAD_HINT = "Use **Reload models** in the sidebar to include this in recommendations."


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient.from_settings(get_settings())


def split_csv(text: str) -> list[str]:
    """Split a comma-separated field into trimmed, non-empty items."""
    return [item.strip() for item in text.split(",") if item.strip()]


def show_error(exc: Exception) -> None:
    """Render an API or connection failure as a readable message."""
    if isinstance(exc, ApiConnectionError):
        st.error(str(exc))
    elif isinstance(exc, ApiError):
        st.error(f"{exc.detail} (HTTP {exc.status_code})")
    else:
        raise exc


def render_navigation() -> str:
    st.sidebar.title("Navigation")
    return str(st.sidebar.selectbox("Page", PAGES, label_visibility="collapsed"))


def render_model_panel(client: ApiClient) -> None:
    """Show model status and the reload button.

    Called after the page body has run, so the status reflects what the page just
    did (for example data that was added a moment ago).
    """
    st.sidebar.divider()
    st.sidebar.subheader("Models")

    if st.sidebar.button("Reload models"):
        try:
            count = client.reload()
            st.sidebar.success(f"Models rebuilt from {count} opportunities.")
        except (ApiError, ApiConnectionError) as exc:
            st.sidebar.error(str(exc))

    try:
        status = client.readiness()
    except (ApiError, ApiConnectionError) as exc:
        st.sidebar.error(str(exc))
        return
    if not status.ready:
        st.sidebar.warning("Not built yet. Add opportunities, then reload.")
    elif status.stale:
        st.sidebar.warning("Data changed since the last build. Reload to include it.")
    else:
        st.sidebar.success(
            f"Ready: {status.opportunities} opportunities, {status.interactions} interactions."
        )


def render_recommendations(client: ApiClient) -> None:
    st.header("Get Personalized Recommendations")
    col1, col2 = st.columns(2)

    with col1:
        query = st.text_input(
            "Search Query (optional)", placeholder="e.g., 'Python developer', 'data science'"
        )
        user_id = st.number_input("User ID (optional)", min_value=0, step=1, value=0)
        k = st.slider("Number of Recommendations", 1, 20, 5)

    with col2:
        alpha = st.slider(
            "Hybrid Weight (Content ↔ Collaborative)",
            0.0,
            1.0,
            0.5,
            help="0.0 = Pure Collaborative, 1.0 = Pure Content-Based",
        )
        include_reasons = st.checkbox("Show Explanation", value=True)

    if not st.button("Get Recommendations", type="primary"):
        return

    try:
        results = client.recommend(
            query=query if query.strip() else None,
            user_id=int(user_id) if user_id > 0 else None,
            k=k,
            alpha=alpha,
            include_reasons=include_reasons,
        )
    except (ApiError, ApiConnectionError) as exc:
        show_error(exc)
        return

    if not results:
        st.warning("No recommendations found. Try adjusting your query or user ID.")
        return

    st.success(f"Found {len(results)} recommendations")
    for position, item in enumerate(results, 1):
        with st.container():
            st.markdown(f"### {position}. {item.title}")
            st.write(item.description)
            if item.score is not None:
                st.progress(max(0.0, min(item.score, 1.0)))
            if item.reason and include_reasons:
                st.info(f"💡 **Reason:** {item.reason}")
            st.divider()


def render_add_opportunity(client: ApiClient) -> None:
    st.header("Add New Opportunity")
    with st.form("opportunity_form"):
        opportunity_id = st.number_input("Opportunity ID", min_value=1, step=1)
        title = st.text_input("Title *", placeholder="e.g., Senior ML Engineer")
        description = st.text_area("Description *", placeholder="Detailed description...")

        col1, col2, col3 = st.columns(3)
        with col1:
            category = st.text_input("Category", placeholder="e.g., Technology")
        with col2:
            location = st.text_input("Location", placeholder="e.g., Remote, New York")
        with col3:
            opportunity_type = st.selectbox("Type", OPPORTUNITY_TYPES)

        skills = st.text_input(
            "Skills Required (comma-separated)", placeholder="e.g., Python, TensorFlow, NLP"
        )
        submitted = st.form_submit_button("Add Opportunity", type="primary")

    if not submitted:
        return
    if not title.strip() or not description.strip():
        st.error("Title and Description are required")
        return
    try:
        client.create_opportunity(
            opportunity_id=int(opportunity_id),
            title=title.strip(),
            description=description.strip(),
            skills_required=split_csv(skills),
            category=category,
            location=location,
            opportunity_type=opportunity_type or "",
        )
    except (ApiError, ApiConnectionError) as exc:
        show_error(exc)
        return
    st.success(f"Opportunity {int(opportunity_id)} added! {RELOAD_HINT}")


def render_add_user(client: ApiClient) -> None:
    st.header("Create User Profile")
    with st.form("user_form"):
        user_id = st.number_input("User ID", min_value=1, step=1)
        profile_text = st.text_area(
            "Profile Text", placeholder="Describe your background, interests, goals..."
        )
        skills = st.text_input(
            "Skills (comma-separated)", placeholder="e.g., Python, Machine Learning, SQL"
        )
        interests = st.text_input(
            "Interests (comma-separated)", placeholder="e.g., AI, Data Science, Web Development"
        )
        experience = st.text_area("Experience", placeholder="Your work/education experience...")
        submitted = st.form_submit_button("Create User", type="primary")

    if not submitted:
        return
    try:
        client.create_user(
            user_id=int(user_id),
            profile_text=profile_text,
            skills=split_csv(skills),
            interests=split_csv(interests),
            experience=experience,
        )
    except (ApiError, ApiConnectionError) as exc:
        show_error(exc)
        return
    st.success(f"User {int(user_id)} created! {RELOAD_HINT}")


def render_record_interaction(client: ApiClient) -> None:
    st.header("Record User Interaction")
    with st.form("interaction_form"):
        user_id = st.number_input("User ID", min_value=1, step=1)
        opportunity_id = st.number_input("Opportunity ID", min_value=1, step=1)
        event_type = st.selectbox("Event Type", EVENT_TYPES)
        weight = st.slider("Weight", 0.1, 5.0, 1.0, 0.1, help="Higher weight = stronger signal")
        submitted = st.form_submit_button("Record Interaction", type="primary")

    if not submitted:
        return
    try:
        client.record_interaction(
            user_id=int(user_id),
            opportunity_id=int(opportunity_id),
            event_type=event_type,
            weight=float(weight),
        )
    except (ApiError, ApiConnectionError) as exc:
        show_error(exc)
        return
    st.success(f"Interaction recorded! {RELOAD_HINT}")


def main() -> None:
    st.set_page_config("Opportunity Recommender", layout="wide")
    st.title("Opportunity Recommendation System")

    client = get_client()
    page = render_navigation()
    if page == "Recommendations":
        render_recommendations(client)
    elif page == "Add Opportunity":
        render_add_opportunity(client)
    elif page == "Add User":
        render_add_user(client)
    else:
        render_record_interaction(client)
    render_model_panel(client)


if __name__ == "__main__":
    main()
