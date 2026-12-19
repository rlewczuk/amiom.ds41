# SPDX-License-Identifier: Apache-2.0
"""amiom-convert: offline lossless DeepSeek-V4.1-Flash-1214 portable GGUF v3 converter and staging verifier."""

import argparse
import sys

from amiom_convert import build, stage, verify


def commands() -> tuple:
    """Registered subcommands: build, verify, stage-check."""
    return (build, verify, stage)


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error."""
    parser = argparse.ArgumentParser(prog="amiom-convert", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for module in commands():
        module.add_parser(sub).set_defaults(run=module.run)
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parser.parse_args(argv)
    except SystemExit as err:
        return err.code if isinstance(err.code, int) else 2
    try:
        return args.run(args)
    except (ValueError, OSError) as err:
        print(f"amiom-convert: error: {err}", file=sys.stderr)
        return 1
