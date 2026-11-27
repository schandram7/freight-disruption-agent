#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from freight_agent.cli import main  # noqa: E402

main()
