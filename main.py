import requests, json, os, re
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import numpy as np
from langgraph.graph import StateGraph, END
from typing import TypedDict
from langchain_mistralai import ChatMistralAI
from datetime import date, datetime, timedelta

load_dotenv()

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
llm = ChatMistralAI(model="mistral-small-latest")

PROFILE_PATH = "data/profile.txt"
CACHE_PATH = "data/embedded_jobs.json"
STORAGE_PATH = "data/job_storage.json"
CACHE_META_PATH = "data/cache_meta.json"
CACHE_MAX_AGE_HOURS = 6
THRESHOLD = 0.40

RENAISSANCE_PATTERN = re.compile(
    r"Please mention the word.*?read this and see (you're|they're) human\.",
    re.IGNORECASE | re.DOTALL,
)
LEFTOVER_TAG_PATTERN = re.compile(r"\*\*[A-Z]+\*\*\s+[A-Za-z0-9+/=]{20,}")

class JobPilotState(TypedDict):
    profile_text: str
    profile_vector: list
    raw_jobs: list
    embedded_jobs: list
    ranked_jobs: list


def clean_html(description: str) -> str:
    soup = BeautifulSoup(description, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)

    text = RENAISSANCE_PATTERN.sub("", text)
    text = LEFTOVER_TAG_PATTERN.sub("", text)

    return text.strip()

def embed(text: str) -> list:
    return embedding_model.encode(text).tolist()


def cosine_similarity(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def upsert_job(storage: dict, entry: dict) -> dict:
    job_id = entry["job"]["id"]

    if job_id not in storage:
        storage[job_id] = {
            "job": entry["job"],
            "score": entry["score"],
            "draft": entry.get("draft"),
            "first_seen": str(date.today()),
            "applied": False,
        }
    else:
        storage[job_id]["job"] = entry["job"]
        storage[job_id]["score"] = entry["score"]
        storage[job_id]["draft"] = entry.get("draft")

    return storage

def mark_applied(job_id: str, applied: bool = True):
    with open(STORAGE_PATH) as f:
        storage = json.load(f)

    if job_id not in storage:
        print("Job id is not found")
        return

    storage[job_id]["applied"] = applied

    with open(STORAGE_PATH, "w") as f:
        json.dump(storage, f, indent=2)


def rerank_for_new_profile(profile_text: str):
    with open(PROFILE_PATH, "w") as f:
        f.write(profile_text)

    profile_vector = embed(profile_text)

    with open(CACHE_PATH) as f:
        embedded_jobs = json.load(f)

    state = {
        "profile_text": profile_text,
        "profile_vector": profile_vector,
        "embedded_jobs": embedded_jobs,
    }

    state.update(rank_jobs_node(state))
    state.update(draft_outreach_node(state))
    state.update(persist_jobs_node(state))

def is_cache_fresh() -> bool:
    if not os.path.exists(CACHE_META_PATH):
        return False

    with open(CACHE_META_PATH) as f:
        meta = json.load(f)

    saved_at = datetime.fromisoformat(meta["saved_at"])
    age = datetime.now() - saved_at

    return age < timedelta(hours=CACHE_MAX_AGE_HOURS)

# ---- Nodes ----

def load_profile_node(state: JobPilotState) -> dict:
    with open(PROFILE_PATH) as f:
        text = f.read()
    return {"profile_text": text, "profile_vector": embed(text)}


def fetch_jobs_node(state: JobPilotState) -> dict:
    response = requests.get("https://remoteok.com/api")
    jobs = response.json()
    return {"raw_jobs": jobs[1:]}


def embed_jobs_node(state: JobPilotState) -> dict:
    embedded_jobs = []
    raw_jobs = state["raw_jobs"]
    for i, job in enumerate(raw_jobs):
        print(f"Embedding {i+1}/{len(raw_jobs)}")
        job["description"] = clean_html(job["description"])
        vector = embed(job["description"])
        embedded_jobs.append({"job": job, "vector": vector})

    with open(CACHE_PATH, "w") as f:
        json.dump(embedded_jobs, f)

    with open(CACHE_META_PATH, "w") as f:
        json.dump({"saved_at": datetime.now().isoformat()}, f)

    return {"embedded_jobs": embedded_jobs}


def load_cache_node(state: JobPilotState) -> dict:
    print("Loading cached embeddings...")
    with open(CACHE_PATH) as f:
        return {"embedded_jobs": json.load(f)}


def rank_jobs_node(state: JobPilotState) -> dict:
    profile_vector = state["profile_vector"]
    for entry in state["embedded_jobs"]:
        entry["score"] = cosine_similarity(profile_vector, entry["vector"])
    ranked = sorted(state["embedded_jobs"], key=lambda x: x["score"], reverse=True)
    return {"ranked_jobs": ranked}


def print_results_node(state: JobPilotState) -> dict:
    for entry in state["ranked_jobs"][:10]:
        draft = entry.get("draft", "")
        print(f'Position: {entry["job"]["position"]}, Company: {entry["job"]["company"]}, Score: {round(entry["score"], 3)}, Draft: {draft}')
    return {}

def draft_outreach_node(state: JobPilotState) -> dict:
    top_jobs = [entry for entry in state["ranked_jobs"] if entry["score"] > THRESHOLD]

    for i, entry in enumerate(top_jobs):
        print(f"Drafting {i+1}/{len(top_jobs)}")
        job = entry["job"]

        prompt = f"""You are helping a job candidate write the opening line of a cover letter.

            Candidate profile:
            {state["profile_text"]}

            Job description:
            {job["description"]}

            Write a 2-4 sentence paragraph, in the candidate's voice (first person), explaining why
            this role is a good fit. Only reference skills, experience, or interests that are
            explicitly mentioned in the candidate profile above — do not invent specific projects,
            years of experience, or achievements that are not stated. If the fit is weak, it is fine
            to keep the paragraph general rather than fabricating a stronger connection.
            Do not include a greeting or sign-off — just the paragraph."""

        response = llm.invoke(prompt)
        entry["draft"] = response.content

    return {"ranked_jobs": state["ranked_jobs"]}

def persist_jobs_node(state: JobPilotState) -> dict:
    if os.path.exists(STORAGE_PATH):
        with open(STORAGE_PATH) as f:
            storage = json.load(f)
    else:
        storage = {}

    for entry in state["ranked_jobs"]:
        if entry["score"] > THRESHOLD:
            storage = upsert_job(storage, entry)

    with open(STORAGE_PATH, "w") as f:
        json.dump(storage, f, indent=2)

    return {}


# ---- Conditional edge ----

def check_cache(state: JobPilotState) -> str:
    if os.path.exists(CACHE_PATH) and is_cache_fresh():
        return "cached"
    return "not_cached"


# ---- Graph ----

graph = StateGraph(JobPilotState)

graph.add_node("load_profile", load_profile_node)
graph.add_node("fetch_jobs", fetch_jobs_node)
graph.add_node("embed_jobs", embed_jobs_node)
graph.add_node("load_cache", load_cache_node)
graph.add_node("rank_jobs", rank_jobs_node)
graph.add_node("draft_outreach", draft_outreach_node)
graph.add_node("persist_jobs", persist_jobs_node)
graph.add_node("print_results", print_results_node)

graph.set_entry_point("load_profile")
graph.add_conditional_edges(
    "load_profile",
    check_cache,
    {"cached": "load_cache", "not_cached": "fetch_jobs"},
)
graph.add_edge("fetch_jobs", "embed_jobs")
graph.add_edge("embed_jobs", "rank_jobs")
graph.add_edge("load_cache", "rank_jobs")
graph.add_edge("rank_jobs", "draft_outreach")
graph.add_edge("draft_outreach", "persist_jobs")
graph.add_edge("persist_jobs", "print_results")
graph.add_edge("print_results", END)

app = graph.compile()

if __name__ == "__main__":
    app.invoke({})