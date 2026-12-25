"""Find the oscilloscope's address: --host, then $OSCOPE_HOST, then the saved answer, then ask."""
import os, socket, sys

CONFIG = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "oscope-toys", "host")


def identify(host):
    """Model name of the instrument at host; raises OSError if it does not answer."""
    with socket.create_connection((host, 5025), 5) as s:
        s.settimeout(5)
        s.sendall(b"*IDN?\n")
        parts = s.makefile("rb").readline().decode(errors="replace").strip().split(",")
    if len(parts) < 2:
        raise OSError("it did not identify itself as an instrument")
    return " ".join(parts[:2])


def get_host(cli=None):
    if cli:
        return cli
    if os.environ.get("OSCOPE_HOST", "").strip():
        return os.environ["OSCOPE_HOST"].strip()
    try:
        with open(CONFIG) as f:
            if host := f.read().strip():
                return host
    except FileNotFoundError:
        pass
    if not sys.stdin.isatty():
        sys.exit("No oscilloscope address. Set OSCOPE_HOST or pass --host.")
    try:
        while True:
            host = input("Oscilloscope IP address or hostname: ").strip()
            if not host:
                continue
            try:
                print(f"Found {identify(host)}")
                break
            except (OSError, UnicodeError) as e:
                print(f"Could not reach a scope at {host}: {e}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    with open(CONFIG, "w") as f:
        f.write(host + "\n")
    print(f"Saved to {CONFIG}. Delete that file to be asked again.\n")
    return host
