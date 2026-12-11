from openai import AsyncOpenAI
from app.providers.base import BaseLLMProvider

class OpenRouterProvider(BaseLLMProvider):
    async def generate_response(
            self, 
            messages:list[dict], 
            model:str,
            api_key:str
            )->str:
        client=AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )

        try:
            response=await client.chat.completions.create(
                model=model,
                messages=messages
            )
            # temporary debugging
            print("OpenRouter response type:",type(response))
            print("OpenRouter response:",repr(response)[:1000])

            if isinstance(response,str):
                raise RuntimeError(f"Expected on API response object but received a string:"f"{response[:500]}")

            
            content=response.choices[0].message.content
            
            if not content:
                raise RuntimeError(
                    "OpenRouter returned an empty response."
                )
            return content

        finally:
            await client.close()
        