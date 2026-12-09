"""Print hotkeys and expressions of the model loaded in VTube Studio, to fill configs/default.yaml.

Usage:
    python -m vtaffect.avatar.vts_inspect
    python -m vtaffect.avatar.vts_inspect --test-expression Happy.exp3.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging

from vtaffect.avatar.vts import VTubeStudioAvatar
from vtaffect.config import add_config_args, load_config


async def _run(cfg, test_expression: str | None) -> None:
    av = VTubeStudioAvatar(cfg.avatar.vts)
    await av.connect()
    print(json.dumps(await av.refresh_model_info(), indent=2))
    if test_expression:
        await av._req("ExpressionActivationRequest", {"expressionFile": test_expression, "active": True})
        await asyncio.sleep(2)
        await av._req("ExpressionActivationRequest", {"expressionFile": test_expression, "active": False})
    await av.vts.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = add_config_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--test-expression", default=None)
    args = ap.parse_args()
    asyncio.run(_run(load_config(args.config, args.overrides), args.test_expression))


if __name__ == "__main__":
    main()
