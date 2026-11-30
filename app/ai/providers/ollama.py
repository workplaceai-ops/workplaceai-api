import httpx
from app.core.config import settings
async def chat_with_ollama(messages: list[dict[str,str]]) -> str:
    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
        r = await client.post(f'{settings.ollama_base_url}/api/chat', json={'model':settings.ollama_model,'messages':messages,'stream':False})
        r.raise_for_status()
    answer = r.json().get('message',{}).get('content','')
    if not answer.strip(): raise ValueError('Ollama returned an empty response')
    return answer.strip()
