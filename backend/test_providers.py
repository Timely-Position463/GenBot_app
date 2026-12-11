import asyncio
import os

from dotenv import load_dotenv

from app.providers.gemini import GeminiProvider
from app.providers.openrouter import OpenRouterProvider

# load_dotenv()
from pathlib import Path

ENV_PATH=Path(__file__).resolve().parent/".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

print("ENV file exists:",ENV_PATH.exists())
print("Gemini key loaded:",bool(os.getenv("GEMINI_API_KEY")))
print("OpenRouter key loaded:",bool(os.getenv("OPENROUTER_API_KEY")))


MESSAGES=[
    {
        "role":"system",
        "content":"You are GenBot, a helpful AI assistant. Keep answers concise."
    },
    {
        "role":"user",
        "content":"Explain machine learning in three sentences."
    }
]

async def main():
    print("\n============= GENBOT PROVIDER TEST ===============")

    gemini_key=os.getenv("GEMINI_API_KEY")

    if gemini_key:
        print("\nTesting Gemini...")

        try:
            provider=GeminiProvider()
            response=await provider.generate_response(
                messages=MESSAGES,
                model="gemini-2.5-flash",
                api_key=gemini_key
            )

            print("Gemini response:")
            print(response)

        except Exception as error:
            print("Gemini error:",error)

    else:
        print("\nGemini API key not configured.")

    openrouter_key=os.getenv("OPENROUTER_API_KEY")

    if openrouter_key:
        print("\nTesting OpenRouter...")

        try:
            provider=OpenRouterProvider()
            response=await provider.generate_response(
                messages=MESSAGES,
                model="openai/gpt-oss-20b:free",
                api_key=openrouter_key
            )

            print("OpenRouter response:")
            print(response)

        except Exception as error:
            print("OpenRouter error:",error)

    else:
        print("\nOpenRouter API key not configured.")


if __name__=="__main__":
    asyncio.run(main())