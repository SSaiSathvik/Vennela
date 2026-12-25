"""Interactive client for a local Vennela server. No history is saved."""
import json
from getpass import getpass

import httpx


def main():
    with httpx.Client(base_url="http://127.0.0.1:8000/v1/", trust_env=False, timeout=300) as api:
        setup = api.get("auth/setup-status").raise_for_status().json()["setup_required"]
        action = "setup" if setup else "login"
        if setup:
            print("Create your local account. Use a password of at least 12 characters.")
        credentials = {"username": input("Username: "), "password": getpass("Password: ")}
        tokens = api.post("auth/" + action, json=credentials).raise_for_status().json()
        del credentials
        api.headers["Authorization"] = "Bearer " + tokens["access_token"]
        try:
            while True:
                message = input("You (blank to exit): ").strip()
                if not message:
                    break
                with api.stream("POST", "chat", json={"message": message}) as response:
                    response.raise_for_status()
                    print("Vennela: ", end="", flush=True)
                    for line in response.iter_lines():
                        event = json.loads(line)
                        print(event.get("text", ""), end="", flush=True)
                        if event["done"]:
                            print(" [" + (event.get("error") or event.get("model") or "done") + "]")
                            break
                    else:
                        print(" [connection ended early]")
        finally:
            api.post("auth/logout")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"HTTP {exc.response.status_code}. Check credentials or restart the client to sign in.")
    except httpx.RequestError:
        raise SystemExit("Check that the local FastAPI server is running.")
