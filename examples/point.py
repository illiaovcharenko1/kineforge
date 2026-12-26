# Copyright 2026 Brightforge Software Oy. KineForge Open Weights License 1.0, see LICENSE.
# SPDX-License-Identifier: LicenseRef-KineForge-Open-Weights-1.0
"""Draw where the robot would go.   python examples/point.py picture.png "I am hungry" [scout|ranger]"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kineforge import FOCAL, GRID, VLA

path, say = sys.argv[1], sys.argv[2]
model = VLA("kineforge-2.1-" + (sys.argv[3] if len(sys.argv) > 3 else "scout"))
image = Image.open(path).convert("RGB").resize((256, 256))
turn, meters, sure = model(np.asarray(image), say)

x = (GRID / 2 - np.tan(turn) * FOCAL) * 256 / GRID          # the angle, back on the picture
draw = ImageDraw.Draw(image)
draw.line([(x, 0), (x, 256)], fill=(255, 64, 32), width=3)
image.resize((768, 768)).save("answer.png")
side = "left" if turn > 0 else "right"
print(f"turn {abs(np.degrees(turn)):.0f} degrees to the {side}, about {meters:.1f} m, sure {sure:.2f}, see answer.png")
