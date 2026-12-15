"""One place that turns a crash into something a person can act on.

Whoever runs this is usually not whoever wrote it, and there is no developer in
the room. A stack trace tells them nothing they can do, while hiding the one fact
that matters: the model work is already on disk, so re-running will not repeat it.

Used by every command-line entry point:

    if __name__ == "__main__":
        raise SystemExit(safely.run(main))

Set PIPELINE_TRACEBACK=1 to get the raw exception back when a developer *is*
present.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Callable


def run(main: Callable[[], int], *, saved_work: str = "experiments/<doi>/") -> int:
    """Call `main()` and translate anything it raises into advice."""
    try:
        return main()
    except KeyboardInterrupt:
        print("\nInterrupted. Work already finished is saved; re-run to continue.")
        return 130
    except FileNotFoundError as e:
        print(f"\nSTOPPED: a file this needs is missing — {e}")
        print("  Check the path, and that earlier stages have been run.")
        return 1
    except PermissionError as e:
        print(f"\nSTOPPED: no permission to read or write — {e}")
        return 1
    except json.JSONDecodeError as e:
        print(f"\nSTOPPED: a saved file is not valid JSON — {e}")
        print("  Usually a model reply cut off while being written. Delete that")
        print(f"  file from {saved_work} and run the same command again;")
        print("  only the stage that produced it will be redone.")
        return 1
    except Exception as e:                                   # noqa: BLE001
        # A PDF that will not open is the commonest failure that is not our fault,
        # and the generic message below actively misleads about it — it says "not
        # your paper" when the paper is exactly the problem. PyMuPDF raises
        # EmptyFileError on a zero-byte file and FileDataError on a truncated or
        # non-PDF one; both are named rather than imported so this module stays
        # importable without PyMuPDF.
        if type(e).__name__ in ("EmptyFileError", "FileDataError"):
            print(f"\nSTOPPED: a PDF could not be opened — {e}")
            print("\n  The file is empty, truncated, or not really a PDF. This is a")
            print("  problem with the file rather than with the software.")
            print("  Try opening it in a PDF reader; if that fails too, download it")
            print("  again. Then run the same command.")
            return 1
        print(f"\nSTOPPED: {type(e).__name__}: {e}")
        print("\n  This is a fault in the software, not in your paper or your setup.")
        print(f"  Anything finished before this point is saved in {saved_work},")
        print("  so re-running the same command will not repeat the model work.")
        print("\n  Worth passing on: the line above, and the last thing it printed.")
        if os.environ.get("PIPELINE_TRACEBACK"):
            raise
        print("  For the full detail: PIPELINE_TRACEBACK=1 <the same command>")
        return 1


def guard(main: Callable[[], int], **kwargs) -> None:
    """`raise SystemExit(...)` in one call, for use under `if __name__`."""
    sys.exit(run(main, **kwargs))
