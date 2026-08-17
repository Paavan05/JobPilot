import requests, json, os
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()
model = SentenceTransformer("all-MiniLM-L6-v2")

def clean_html(description: str) -> str:
    soup = BeautifulSoup(description, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


def embed(text: str) -> list:
    vector = model.encode(text)
    return vector.tolist()


def cosine_similarity(a: list, b: list) -> float:
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    
def main():
    CACHE_PATH = "data/embedded_jobs.json"

    url = "https://remoteok.com/api"
    response = requests.get(url)
    jobs = response.json()

    # with open("data/jobs.json", "w") as file:
    #     json.dump(jobs[1:], file, indent=2)

    with open("data/profile.txt") as f:
        profile_text = f.read()

    profile_vector = embed(profile_text)

    if os.path.exists(CACHE_PATH):
        print("Loading cached embeddings...")

        with open(CACHE_PATH) as f:
            embedded_jobs = json.load(f)
    else:
        print("No cache found, embedding jobs...")

        embedded_jobs = []
        for i, job in enumerate(jobs[1:]):
            print(f"Embedding {i+1}/{len(jobs[1:])}")
            job['description'] = clean_html(job['description'])
            vector = embed(job['description'])
            embedded_jobs.append({"job": job, "vector": vector})

        with open(CACHE_PATH, "w") as f:
            json.dump(embedded_jobs, f)

    # print(cosine_similarity(profile_vector, profile_vector)) # gives 0.99999 as both vectors are same. 1 = good, 0 = not matched, -1 = opposite

    for job in embedded_jobs:
        job["score"] = cosine_similarity(profile_vector, job["vector"])

    sorted_jobs = sorted(embedded_jobs, key= lambda x: x['score'], reverse=True)

    for entry in sorted_jobs[:10]:
        print(entry["job"]["position"], entry["job"]["company"], round(entry["score"], 3))

if __name__ == "__main__":
    main()