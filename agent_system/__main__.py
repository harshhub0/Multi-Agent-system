"""Command line entry point."""
from dotenv import load_dotenv
from .graph import ask

def main():
    load_dotenv()
    print("Multi-agent assistant (type 'exit' to quit)")
    while True:
        try: q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt): break
        if q.lower() in {"exit", "quit"}: break
        if q:
            try: print("\nAssistant>", ask(q))
            except Exception as e: print(f"\nRequest failed safely: {type(e).__name__}: {e}")

if __name__ == "__main__": main()
