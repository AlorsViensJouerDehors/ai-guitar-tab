#!/usr/bin/env python3
"""Mock external transcriber: proves protocol v1 end-to-end without any
external model. Usage (as AI_GUITAR_TAB_TRANSCRIBER_CMD template):
  python3 scripts/mock_external_backend.py {input} {output}
Emits a deterministic E-minor arpeggio sized to the input WAV duration,
including string/fret + instrument fields a real guitab/MuScriptor
wrapper would produce."""
import json
import sys
import wave
from pathlib import Path

NOTES = [  # (pitch, string, fret) Em arpeggio + octave
    (40, 6, 0), (47, 5, 2), (52, 4, 2), (55, 3, 0),
    (59, 2, 0), (64, 1, 0), (59, 2, 0), (55, 3, 0),
]


def main() -> int:
    inp, out = Path(sys.argv[1]), Path(sys.argv[2])
    dur = 4.0
    try:
        with wave.open(str(inp)) as w:
            dur = w.getnframes() / w.getframerate()
    except Exception:
        pass
    step = 0.5
    notes = []
    t, i = 0.0, 0
    while t + step <= dur + 1e-9:
        pitch, string, fret = NOTES[i % len(NOTES)]
        notes.append({"start": round(t, 3), "end": round(t + step * 0.9, 3),
                      "pitch": pitch, "amp": 0.8, "string": string, "fret": fret,
                      "instrument": "guitar"})
        t += step
        i += 1
    out.write_text(json.dumps({"protocol": 1, "backend": "mock", "notes": notes}),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
