"""Choose only the two authorized physical devices before importing torch."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
Q=HERE.parent
RUN=HERE/'runs'
RUN.mkdir(exist_ok=True)
sys.path.insert(0,str(Q/'JointStudy'))
from device import pin

def init_card(card):
    if card not in (2,7):raise ValueError("Use physical device 2 or 7")
    pin(card)
