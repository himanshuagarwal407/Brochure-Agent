from openai import OpenAI
import json
import os
import re
from scrapper import fetch_website_links, fetch_website_contents

# ---------------- CONFIG ---------------- #
MODEL = "llama3.2"
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# ---------------- PROMPTS ---------------- #

link_system_prompt = """
You are selecting website links to help write a marketing brochure.

Pick up to 8 useful links like About, Product, Pricing, Careers, Blog, Docs, etc.

Return ONLY valid absolute URLs in JSON:

{
  "links": [
    {"type": "<label>", "url": "<https://...>"}
  ]
}
"""

brochure_system_prompt = """
You are an assistant that analyzes company website content
and creates a professional brochure.

Respond in clean markdown (no code blocks).

Include:
- Overview
- Products/Services
- Customers/Use cases
- Careers/Culture (if available)
"""

# ---------------- HELPERS ---------------- #

def log(msg):
    print(f"\n🔹 {msg}")

def safe_filename(name):
    return re.sub(r'[^a-zA-Z0-9_]', '', name.lower().replace(" ", "_"))

def get_links_user_prompt(url):
    links = fetch_website_links(url)
    prompt = f"Here are links from {url}. Select relevant ones:\n\n"
    prompt += "\n".join(links)
    return prompt

def select_relevant_links(url):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": get_links_user_prompt(url)}
        ],
        response_format={"type": "json_object"}
    )

    result = response.choices[0].message.content
    return json.loads(result)

def fetch_page_and_links(url):
    log(f"Fetching main page: {url}")
    contents = fetch_website_contents(url)

    log(f"Content length: {len(contents)}")

    links_data = select_relevant_links(url)
    links = links_data.get("links", [])

    log(f"Selected {len(links)} relevant links")

    full_content = f"## Landing Page\n\n{contents}\n\n"

    for link in links:
        log(f"Fetching: {link['type']} → {link['url']}")
        page_content = fetch_website_contents(link["url"])

        full_content += f"\n\n## {link['type']}\n\n{page_content}"

    return full_content[:5000]  # limit size

# ---------------- CORE ---------------- #

def generate_brochure(company_name, url):
    log(f"Starting brochure generation for {company_name}")

    content = fetch_page_and_links(url)

    user_prompt = f"""
Company: {company_name}

Use the following content to generate a brochure:

{content}
"""

    log("Calling LLM...")

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": brochure_system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        stream=True
    )

    response = ""

    print("\n📄 Generating Brochure:\n")

    for chunk in stream:
        text = chunk.choices[0].delta.content or ""
        print(text, end="", flush=True)
        response += text

    print("\n\n✅ Generation Complete!")

    # -------- SAVE TO OUTPUTS FOLDER -------- #
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    file_name = f"{safe_filename(company_name)}_brochure.md"
    file_path = os.path.join(output_dir, file_name)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(response)

    print(f"\n📁 Saved as: {file_path}")

# ---------------- ENTRY POINT ---------------- #

if __name__ == "__main__":
    company = "HuggingFace"
    url = "https://huggingface.co"

    generate_brochure(company, url)