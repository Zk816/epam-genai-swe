from functools import lru_cache

from openai import AzureOpenAI, OpenAI

from lawrag.config import settings


@lru_cache(maxsize=1)
def client() -> OpenAI:
    if settings.llm_provider == "dial":
        return AzureOpenAI(azure_endpoint=settings.llm_base_url, api_key=settings.llm_api_key,
                           api_version=settings.llm_api_version)
    return OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)


def chat(system: str, user: str, temperature: float = 0.1, max_tokens: int = 1500) -> str:
    response = client().chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}} if settings.llm_no_thinking else None,
    )
    return (response.choices[0].message.content or "").strip()
