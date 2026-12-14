#!/usr/bin/env python3
"""CLI entry point. Importing this module never initializes CUDA."""

from freeform_nli.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
