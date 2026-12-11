from google import genai
from google.genai import types

import traceback

from app.providers.base import BaseLLMProvider

class GeminiProvider(BaseLLMProvider):
    async def generate_response(self, messages:list[dict], model:str, api_key:str)->str:
        client=genai.Client(api_key=api_key)
        system_instruction=None
        contents=[]

        for message in messages:
            role=message["role"]
            content=message["content"]

            if role=="system":
                system_instruction=content

            elif role=="assistant":
                contents.append({
                    "role":"model",
                    "parts":[{"text":content}]
                })

            elif role=="user":
                contents.append({
                    "role":"user",
                    "parts":[{"text":content}]
                })
        config=types.GenerateContentConfig(
            system_instruction=system_instruction
        ) if system_instruction else None

        try:
            response=await client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )

            if not response.text:
                raise RuntimeError("Gemini returned on empty response.")

            return response.text

        except Exception as error:
            print("Gemini error type:",type(error).__name__)
            print("Gemini error details:",repr(error))
            traceback.print_exc()

        finally:
            await client.aio.aclose()