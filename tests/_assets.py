"""Checks that need assets this repository does not distribute.

Bad Apple!! is not included (README, Data and licence). Checks that read it skip with a SKIP line naming the missing
file instead of failing, so a missing asset is never confused with a regression:
  - run as a script (`python tests/test_x.py`): exit code 77 (SKIP_EXIT) when anything was skipped, 0 when every check
    ran, any other non-zero code on a real failure;
  - under pytest: reported as skipped (test functions and whole-module skips).
Place the video at refs/Bad-Apple-Starter/BadApple!!.mp4 to run them."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAD_APPLE = os.path.join(ROOT, "refs", "Bad-Apple-Starter", "BadApple!!.mp4")
SKIP_EXIT = 77
SKIPPED = "skipped"   # returned by skip_part, so a runner loop can tell a skip from a pass
_skipped = []


def have_bad_apple():
    return os.path.isfile(BAD_APPLE)


def _msg(what):
    return f"SKIP {what}: requires refs/Bad-Apple-Starter/BadApple!!.mp4 (not distributed; see README, Data and licence)"


def _pytest():
    return "_pytest" in sys.modules


def _in_pytest_test():
    return _pytest() and "PYTEST_CURRENT_TEST" in os.environ


def skip_part(what):
    """Record and announce a skipped section; the script keeps running the checks that do not need the asset."""
    print(_msg(what), flush=True); _skipped.append(what)
    if _in_pytest_test():
        import pytest; pytest.skip(_msg(what))
    return SKIPPED


def skip_module(what):
    """Skip the whole script (its module-level code needs the asset)."""
    if _pytest():
        import pytest; pytest.skip(_msg(what), allow_module_level=True)
    print(_msg(what), flush=True); sys.exit(SKIP_EXIT)


def finish():
    """Call at the end of a script that used skip_part: exit SKIP_EXIT if anything was skipped."""
    if _skipped and not _pytest():
        print(f"{len(_skipped)} asset-dependent section(s) skipped", flush=True); sys.exit(SKIP_EXIT)
