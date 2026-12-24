import hmac, os
import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROVIDER = os.environ["PROVIDER"]          # gemini, openai or claude
KEY = os.environ["API_KEY"]
MODEL = os.environ["MODEL"]
PASSWORD = os.environ["APP_PASSWORD"]
assert PROVIDER in ("gemini", "openai", "claude"), "PROVIDER must be gemini, openai or claude"
app = FastAPI()

class File(BaseModel):
    name: str
    type: str
    b64: str = Field(max_length=21_000_000)

class Ask(BaseModel):
    prompt: str = Field(max_length=600_000)
    files: list[File] = Field(default=[], max_length=10)
    web: bool = False

def post(url, headers, body):
    try:
        r = httpx.post(url, headers=headers, json=body, timeout=280)
    except httpx.HTTPError:
        raise HTTPException(502, "Could not reach the AI provider. Try again.")
    if r.is_error:
        print(r.status_code, r.text[:500])
        raise HTTPException(502, f"AI provider returned error {r.status_code}. See server logs.")
    return r.json()

@app.post("/api/ask")
def ask(q: Ask, x_app_password: str = Header("")):
    if not hmac.compare_digest(x_app_password.encode(), PASSWORD.encode()):
        raise HTTPException(401, "Wrong access password.")
    if sum(len(f.b64) for f in q.files) > 21_000_000:
        raise HTTPException(413, "Files are too large.")
    text, src = "", {}
    if PROVIDER == "gemini":
        parts = [{"inline_data": {"mime_type": f.type, "data": f.b64}} for f in q.files]
        body = {"contents": [{"role": "user", "parts": parts + [{"text": q.prompt}]}]}
        if q.web:
            body["tools"] = [{"google_search": {}}]
        j = post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                 {"x-goog-api-key": KEY}, body)
        c = (j.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []))
        for g in c.get("groundingMetadata", {}).get("groundingChunks", []):
            if "web" in g:
                src[g["web"]["uri"]] = g["web"].get("title")
    elif PROVIDER == "openai":
        content = []
        for f in q.files:
            data = f"data:{f.type};base64,{f.b64}"
            content.append({"type": "input_file", "filename": f.name, "file_data": data}
                           if f.type == "application/pdf" else {"type": "input_image", "image_url": data})
        content.append({"type": "input_text", "text": q.prompt})
        body = {"model": MODEL, "input": [{"role": "user", "content": content}]}
        if q.web:
            body["tools"] = [{"type": "web_search"}]
        j = post("https://api.openai.com/v1/responses", {"Authorization": f"Bearer {KEY}"}, body)
        for o in j.get("output", []):
            for c in o.get("content") or []:
                text += c.get("text", "")
                for a in c.get("annotations", []):
                    if a.get("url"):
                        src[a["url"]] = a.get("title")
    else:
        content = [{"type": "document" if f.type == "application/pdf" else "image",
                    "source": {"type": "base64", "media_type": f.type, "data": f.b64}} for f in q.files]
        content.append({"type": "text", "text": q.prompt})
        body = {"model": MODEL, "max_tokens": 12000, "messages": [{"role": "user", "content": content}]}
        if q.web:
            body["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 6}]
        j = post("https://api.anthropic.com/v1/messages",
                 {"x-api-key": KEY, "anthropic-version": "2023-06-01"}, body)
        for c in j["content"]:
            if c["type"] == "text":
                text += c["text"]
            if c["type"] == "web_search_tool_result" and isinstance(c["content"], list):
                for r in c["content"]:
                    src[r["url"]] = r.get("title")
    return {"text": text, "sources": list(src.items())}

app.mount("/", StaticFiles(directory="static", html=True))
