"""Allow `python -m taktvision` invocation."""

from taktvision.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
