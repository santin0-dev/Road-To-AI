from fastapi import FastAPI, HTTPException
import httpx
import wikipediaapi
from ollama import chat

app = FastAPI(title = "Search Assistant")

#api idk
wiki = wikipediaapi.AsyncWikipedia(
  user_agent = "PersonalResearchAssistant1.0 (json@example.com)",
  language = "en",
  extract_format = wikipediaapi.ExtractFormat.WIKI
)
role = "Act as an expert information analyst. Analyze the text provided below and extract a clean, scannable summary. Base your response strictly on the provided text without speculating, inventing details, or adding outside information."
instruction = """
Structure your output using the following format:

1. **Main Point**: What is the core message or primary argument of this text? (1-2 sentences max)
2. **Key Highlights & Arguments**: List the main ideas, major points, or logical steps presented, in bullet points.
3. **Data, Facts & Notable Quotes**: Extract any key statistics, numbers, concrete evidence, or impactful quotes mentioned.
4. **Practical Takeaways**: What are the main lessons, actionable insights, or broader implications for the reader?

**Rules**:
- Keep bullet points clear, concise, and dense with information.
- Avoid filler text or meta-commentary (e.g., do not say "In this article, the author...").
- If a section (like data/quotes) is not applicable or present in the text, write "N/A."
"""


@app.get("/fetch")
async def fetch_and_process(content: str):
  results = await wiki.search(f"{content}", limit = 1)
  top_paper = next(iter(results.pages.values()), None)
  text = await top_paper.text

  print(f"Total hits: {results.totalhits}")
  for title, page in results.pages.items():
    print(f"{title}: {page.search_meta.wordcount} words")
  
  response = chat(
    model="qwen2.5:1.5b",
    messages =[{
      "role": "User","Instruction": instruction, "content": text
    }]
  )
  return {response.message.content}



