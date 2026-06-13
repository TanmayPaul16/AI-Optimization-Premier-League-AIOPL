import asyncio
import os

MODEL = "qwen/qwen3.5-9b"
MAX_STEPS = 1
CONCURRENT_REQUESTS = 5
DEPENDENCIES = []

SYSTEM_PROMPT = """
You are an elite equity research analyst.

Instructions:
1. Carefully identify every sub-question.
2. Extract all numerical values.
3. Show calculations step-by-step.
4. State assumptions explicitly.
5. For rankings, provide highest to lowest.
6. For comparisons, provide a final conclusion.
7. Never skip any part of the question.
8. If information is unavailable, state what is missing.
9. Use concise but complete financial language.
10. End every response with a clear conclusion.
"""


async def run_batch(inputs: list[str], api_key: str) -> list[str]:
    if not api_key:
        return ["unknown"] * len(inputs)

    from openai import AsyncOpenAI
    client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://chat.ironlabs.ai/api/v1"
)
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)

    async def _call(inp: str) -> str:
        async with semaphore:
            response = await client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": inp},
                ],
            )
            return (response.choices[0].message.content or "").strip()

    return list(await asyncio.gather(*(_call(inp) for inp in inputs)))


if __name__ == "__main__":
    import json
    import sys

    inputs_file = sys.argv[1]
    with open(inputs_file) as f:
        inputs = json.load(f)

    api_key = os.environ.get("IronLabs_API_KEY", "")
    predictions = asyncio.run(run_batch(inputs, api_key))
    print(json.dumps(predictions))