"""Independent local streaming check. Only synthetic inputs for benchmarks."""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agent.providers import (
    Finished,
    Message,
    Provider,
    ProviderError,
    Text,
    create_provider,
)
from app.core.config import settings


async def ask(provider: Provider, question: str, stop: float | None):
    start = time.perf_counter()
    first = None

    async def consume():
        nonlocal first
        async for event in provider.stream([Message(role="user", content=question)]):
            if isinstance(event, Text):
                if first is None:
                    first = time.perf_counter() - start
                print(event.delta, end="", flush=True)
            elif isinstance(event, Finished):
                print(
                    f"\n{event.reason} first={first or 0:.3f}s total={time.perf_counter() - start:.3f}s {event.usage}"
                )

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(task, timeout=stop)
    except TimeoutError:
        print("\nCancelled")
    except ProviderError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return False
    return True


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--question")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--cancel-after", type=float)
    p.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow calls to a configured paid provider",
    )
    args = p.parse_args()
    if settings.LLM_PROVIDER != "ollama" and not args.allow_remote:
        p.error("Remote inference requires --allow-remote")
    print(settings.LLM_PROVIDER, settings.LLM_MODEL)
    provider = create_provider()
    try:
        if args.benchmark:
            ok = True
            for q in (
                "What does a campus library do? Use one sentence.",
                "एक वाक्य में बताओ कि कॉलेज की लाइब्रेरी किस काम आती है।",
                "Hinglish mein ek sentence mein batao, campus library ka kya use hai?",
            ):
                ok = await ask(provider, q, None) and ok
            return ok
        if args.question:
            return await ask(provider, args.question, args.cancel_after)
        while True:
            q = input("Question (/quit to exit): ").strip()
            if q == "/quit" or not q:
                return True
            await ask(provider, q, args.cancel_after)
    finally:
        await provider.aclose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(0 if asyncio.run(main()) else 1)
    except (EOFError, KeyboardInterrupt):
        print("\nStopped")
    except ProviderError as exc:
        raise SystemExit(str(exc)) from None
