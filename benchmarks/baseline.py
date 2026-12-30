# Deliberately flawed baseline. Suppresses overlapping DIFFERENT classes.
from benchmark import nms as reference

def nms(rows, threshold):
    return reference([(*r[:5],0) for r in rows],threshold)
