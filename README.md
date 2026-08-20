# 🧭 JobPilot

I built this because I was tired of scrolling through job boards manually, opening the same tabs, and never remembering which ones I'd already looked at. JobPilot pulls in remote job listings, figures out which ones actually match my background, drafts a cover-letter opener for the good ones, and keeps track of what I've applied to — all through a dashboard I can just open and check.

It's not a tutorial project. I built it from scratch, piece by piece, mostly to get real hands-on experience with LangGraph, embeddings, and building something that actually has to keep working over time instead of just running once and being done.

## What it actually does

1. Pulls live job listings from RemoteOK
2. Strips out the HTML junk in job descriptions (RemoteOK's raw descriptions are a mess — there's even a hidden anti-spam phrase buried in some of them that I had to specifically filter out)
3. Embeds your profile and every job description locally (no API costs for this part) and ranks jobs by how well they actually match, using cosine similarity
4. For anything above a quality threshold, drafts a short, grounded "why I'm a good fit" paragraph using Mistral — grounded meaning it's instructed to only reference things actually in your profile, not invent experience you don't have
5. Remembers what it's already seen between runs, so it's not starting from zero every time, and tracks a permanent "did I actually apply to this" flag that only you can set
6. Shows all of it in a dashboard where you can search, sort, filter out what you've already applied to, and edit your profile on the fly (which re-ranks and re-drafts everything against the new version)
7. Can run on its own in the background every few hours to keep pulling fresh listings, so you're not the one who has to remember to check

## Why it's built this way

**LangGraph instead of a plain script.** The pipeline branches — if there's a fresh cache of embedded jobs, it skips straight to ranking; if not, it fetches and embeds first. That's a real fork in the logic, not just an if-statement buried in a function, so it made sense to model it as an actual graph with nodes and conditional edges.

**Local embeddings, not an API.** `all-MiniLM-L6-v2` runs on your own machine for free. Given this is something I wanted to run repeatedly and eventually automate, paying per-call for something that can run locally didn't make sense.

**A fixed score threshold instead of "top N."** I actually tested this the wrong way first — grabbing the top 30% of ranked jobs regardless of score — and it was drafting cover letters for painters, electricians, and ship surveyors because they happened to rank in the top 30% of a mediocre batch. A fixed score cutoff means only jobs that are *actually* relevant get a drafted opener, no matter how many jobs came back that day.

**The "applied" status is never automated.** The pipeline can tell you a job is a good match and hand you a draft, but it will never claim to have applied on your behalf. That's a real action with real consequences, and it only gets set when I explicitly say so, through the dashboard toggle.

**The scheduler runs as its own separate process**, not inside the dashboard. Streamlit reruns the whole script on basically any interaction, so anything that starts a background job from inside the dashboard file itself would spin up duplicates every time you clicked something. Keeping it separate means there's exactly one scheduler running, independent of whether the dashboard's even open.

## Tech stack

- **LangGraph** — pipeline orchestration with conditional branching
- **sentence-transformers** (`all-MiniLM-L6-v2`) — local embeddings
- **Mistral AI** (`mistral-small-latest`) via `langchain-mistralai` — drafting
- **BeautifulSoup** — HTML cleanup
- **APScheduler** — background automation
- **Streamlit** — dashboard, with custom CSS for the card layout and mobile responsiveness

## Project structure

```
.
├── main.py          # the pipeline itself — nodes, graph, ranking, drafting, persistence
├── dashboard.py       # Streamlit UI — view, search, sort, filter, edit profile, mark applied
├── scheduler.py       # runs the pipeline automatically on an interval
└── data/
    ├── profile.txt              # your profile, editable from the dashboard too
    ├── embedded_jobs.json       # cached job embeddings
    ├── cache_meta.json          # when the cache was last refreshed
    └── job_storage.json         # persisted, ranked jobs with scores, drafts, and applied status
```

## Running it

You'll want two terminals open at once — the dashboard and the scheduler are separate processes on purpose.

```bash
pip install -r requirements.txt
```

Add a `.env` with your Mistral key:
```
MISTRAL_API_KEY=your_key_here
```

**Terminal 1 — the dashboard:**
```bash
streamlit run dashboard.py
```

**Terminal 2 — automated background refreshes:**
```bash
python scheduler.py
```

The dashboard alone works fine too if you'd rather hit "Refresh" manually instead of leaving the scheduler running.

## A few honest limitations

- The match score comes from semantic similarity alone, so a job that's textually similar to your profile but wrong in some way a human would catch instantly (wrong seniority level, wrong domain) can still score reasonably well. It's a first filter, not a final judgment.
- The drafted paragraphs are openers, not full cover letters — they're meant to be a starting point you edit, not something you paste in as-is.
- It only pulls from RemoteOK right now. Adding more sources is a natural next step if I keep building on this.