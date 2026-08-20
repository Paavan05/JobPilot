import streamlit as st
import json, os
from datetime import datetime
from main import STORAGE_PATH, PROFILE_PATH, CACHE_PATH, mark_applied

st.set_page_config(page_title="JobPilot", page_icon="🧭", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1000px; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff0d;
        border: 1px solid #ffffff1a !important;
        border-radius: 14px !important;
        margin-bottom: 20px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        padding: 22px 26px;
    }

    .job-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 8px;
    }

    .job-title { font-size: 1.25rem; font-weight: 700; margin: 0; word-break: break-word; }
    .job-company { font-size: 0.95rem; opacity: 0.7; margin: 2px 0 0 0; }

    .score-badge {
        background: #2e7d5b;
        color: white;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        white-space: nowrap;
        flex-shrink: 0;
    }

    .meta-row {
        display: flex;
        gap: 18px;
        flex-wrap: wrap;
        font-size: 0.85rem;
        opacity: 0.75;
        margin: 10px 0 14px 0;
    }

    .tag-pill {
        display: inline-block;
        background: #ffffff14;
        border: 1px solid #ffffff26;
        border-radius: 999px;
        padding: 3px 11px;
        margin: 0 6px 6px 0;
        font-size: 0.78rem;
        opacity: 0.85;
    }

    .draft-box {
        background: #ffffff0a;
        border-left: 3px solid #2e7d5b;
        padding: 12px 16px;
        border-radius: 6px;
        font-size: 0.9rem;
        line-height: 1.5;
        margin-top: 14px;
        word-break: break-word;
    }

    .draft-label {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        opacity: 0.6;
        margin-bottom: 6px;
    }

    a.apply-btn {
        display: inline-flex;
        align-items: center;
        background: #2e7d5b;
        color: white !important;
        text-decoration: none !important;
        padding: 9px 20px;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        text-align: center;
        line-height: 1.2;
        margin-top: 2px;
    }
    a.apply-btn:hover { background: #256a4d; }

    div[data-testid="stExpander"] {
        margin-top: 16px;
        margin-bottom: 4px;
    }

    div[data-testid="stHorizontalBlock"] {
        align-items: center;
        margin-top: 18px;
    }
    div[data-testid="stCheckbox"] {
        display: flex;
        justify-content: flex-end;
    }

    /* ---- Responsive: tablets ---- */
    @media (max-width: 768px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: 16px 16px; }
        .job-title { font-size: 1.1rem; }
        .meta-row { gap: 10px; font-size: 0.8rem; }
    }

    /* ---- Responsive: phones ---- */
    @media (max-width: 480px) {
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 10px !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: 12px 12px; }
        .job-header { flex-direction: column; align-items: flex-start; }
        .score-badge { align-self: flex-start; }
        .job-title { font-size: 1rem; }
        .draft-box { font-size: 0.85rem; padding: 10px 12px; }
        a.apply-btn { width: 100%; }
    }
</style>
""", unsafe_allow_html=True)


def load_storage() -> dict:
    with open(STORAGE_PATH) as f:
        return json.load(f)


def format_date(iso_string) -> str:
    if not iso_string:
        return "Unknown"
    try:
        return datetime.fromisoformat(iso_string).strftime("%b %d, %Y")
    except ValueError:
        return "Unknown"


def format_salary(job: dict):
    lo, hi = job.get("salary_min", 0), job.get("salary_max", 0)
    if not lo and not hi:
        return None
    return f"${lo:,} – ${hi:,}"


def build_header_html(job: dict, score_pct: float) -> str:
    tags_html = "".join(f'<span class="tag-pill">{t}</span>' for t in job.get("tags", []))
    salary = format_salary(job)
    salary_html = f'<span>💰 {salary}</span>' if salary else ""
    location = job.get("location") or "Remote"
    company = job.get("company", "").strip()

    return (
        '<div class="job-header">'
        f'<div><p class="job-title">{job["position"]}</p>'
        f'<p class="job-company">{company}</p></div>'
        f'<span class="score-badge">{score_pct}% match</span>'
        '</div>'
        '<div class="meta-row">'
        f'<span>📍 {location}</span>'
        f'<span>🗓️ Posted {format_date(job.get("date"))}</span>'
        f'{salary_html}'
        '</div>'
        f'<div>{tags_html}</div>'
    )


def build_draft_html(draft: str) -> str:
    return (
        '<div class="draft-box">'
        '<div class="draft-label">Drafted cover letter opener</div>'
        f'{draft}'
        '</div>'
    )


# ---------------- Sidebar: profile editor ----------------
with st.sidebar:
    st.header("Your Profile")

    with open(PROFILE_PATH) as f:
        current_profile = f.read()

    profile_input = st.text_area(
        "Profile", value=current_profile, height=500, label_visibility="collapsed"
    )

    if st.button("💾 Save & Re-rank", use_container_width=True):
        if not os.path.exists(CACHE_PATH):
            st.error("Run '↻ Refresh' at least once before saving a profile edit.")
        else:
            with st.spinner("Re-ranking and drafting against your new profile..."):
                from main import rerank_for_new_profile
                rerank_for_new_profile(profile_input)
            st.rerun()

# ---------------- Header ----------------
st.title("🧭 JobPilot")
st.caption("Ranked matches from your last pipeline run")

if st.button("↻ Refresh"):
    with st.spinner("Running pipeline — this can take a few minutes..."):
        from main import app
        app.invoke({})
    st.rerun()

st.divider()

# ---------------- Load data ----------------
try:
    storage = load_storage()
except FileNotFoundError:
    st.info("No data yet — click Refresh to run the pipeline for the first time.")
    st.stop()

if not storage:
    st.info("No matches above threshold yet — click Refresh to run the pipeline.")
    st.stop()

# ---------------- Filter / sort / hide controls ----------------
ctrl1, ctrl2, ctrl3 = st.columns([3, 2, 2])

with ctrl1:
    search_query = st.text_input(
        "Search", placeholder="🔍 Search position, company, or tag...", label_visibility="collapsed"
    )

with ctrl2:
    sort_by = st.selectbox(
        "Sort by",
        [
            "Score (high to low)",
            "Score (low to high)",
            "Salary (high to low)",
            "Salary (low to high)",
        ],
        label_visibility="collapsed",
    )

with ctrl3:
    hide_applied = st.checkbox("Hide applied jobs")

st.divider()

# ---------------- Apply filter ----------------
jobs = list(storage.items())

if search_query:
    q = search_query.lower()
    jobs = [
        (jid, e) for jid, e in jobs
        if q in e["job"]["position"].lower()
        or q in e["job"]["company"].lower()
        or any(q in t.lower() for t in e["job"].get("tags", []))
    ]

if hide_applied:
    jobs = [(jid, e) for jid, e in jobs if not e.get("applied", False)]

# ---------------- Apply sort ----------------
sort_key_map = {
    "Score (high to low)": (lambda item: item[1]["score"], True),
    "Score (low to high)": (lambda item: item[1]["score"], False),
    "Salary (high to low)": (lambda item: item[1]["job"].get("salary_max", 0), True),
    "Salary (low to high)": (lambda item: item[1]["job"].get("salary_max", 0), False),
}

sort_key, sort_reverse = sort_key_map[sort_by]
jobs.sort(key=sort_key, reverse=sort_reverse)

st.caption(f"📋 {len(jobs)} job{'s' if len(jobs) != 1 else ''} found")

if not jobs:
    st.info("No jobs match your current filters.")
    st.stop()

# ---------------- Job list ----------------
for job_id, entry in jobs:
    job = entry["job"]
    score_pct = round(entry["score"] * 100, 1)

    with st.container(border=True):
        st.markdown(build_header_html(job, score_pct), unsafe_allow_html=True)

        with st.expander("Job description"):
            st.write(job.get("description", ""))

        if entry.get("draft"):
            st.markdown(build_draft_html(entry["draft"]), unsafe_allow_html=True)

        col_a, col_b = st.columns([6, 1])
        with col_a:
            if job.get("apply_url"):
                st.markdown(
                    f'<a class="apply-btn" href="{job["apply_url"]}" target="_blank">Apply →</a>',
                    unsafe_allow_html=True,
                )
        with col_b:
            applied = st.checkbox(
                "Applied",
                value=entry.get("applied", False),
                key=f"applied_{job_id}",
            )
            if applied != entry.get("applied", False):
                mark_applied(job_id, applied)
                st.rerun()