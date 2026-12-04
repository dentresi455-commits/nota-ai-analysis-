"""Reproducible offline PDF benchmark for a generated, engraved complex score.
Expected notes/timing are independent of the optical engine output.
This is not a benchmark of photographed or handwritten scores.
"""
import json
import os
from collections import Counter
from pathlib import Path
import subprocess
import tempfile
from score_sources import read_optical_pdf

# Single written staff with eighths, rests, dots, flats, sharps and dyads.
SCORE=r'''\version "2.24.0"
\paper { #(set-paper-size "a4") }
\header { title = "Nota optical benchmark" tagline = ##f }
\score {
  \new Staff \absolute {
    \clef treble \key c \major \time 4/4
    c'4 des'8 e'8 <fis' a'>4 g'4 |
    a'4. bes'8 r4 <c'' e''>4 |
    f'4 fis'4 g'8 a'8 b'4 |
    <d' f'>2 e'4 c'4 \bar "|."
  }
  \layout { }
}
'''
EXPECTED=[
    (60,0,1),(61,1,.5),(64,1.5,.5),(66,2,1),(69,2,1),(67,3,1),
    (69,4,1.5),(70,5.5,.5),(72,7,1),(76,7,1),
    (65,8,1),(66,9,1),(67,10,.5),(69,10.5,.5),(71,11,1),
    (62,12,2),(65,12,2),(64,14,1),(60,15,1)
]

def main():
    with tempfile.TemporaryDirectory(prefix="nota_engraved_") as directory:
        root=Path(directory)
        (root/"score.ly").write_text(SCORE)
        subprocess.run(["lilypond","-dno-point-and-click","-o",str(root/"score"),str(root/"score.ly")],check=True,timeout=90)
        pdf=(root/"score.pdf").read_bytes()
        if os.getenv("NOTA_FIXTURE_OUTPUT"):
            Path(os.environ["NOTA_FIXTURE_OUTPUT"]).write_bytes(pdf)
        result=read_optical_pdf(pdf,timeout=120)
    actual=[(e["midi"],round(e["onset_beats"],4),round(e["duration_beats"],4)) for e in result["events"]]
    truth=Counter(EXPECTED)
    found=Counter(actual)
    match=sum((truth&found).values())
    pitch_match=sum((Counter(e[0] for e in EXPECTED)&Counter(e[0] for e in actual)).values())
    report={"source":"independently engraved synthetic score, actual local Audiveris engine",
            "expected_events":len(EXPECTED),"recognized_events":len(actual),"pitch_multiset_matches":pitch_match,
            "exact_pitch_onset_duration_matches":match,
            "event_precision":round(match/max(1,len(actual)),4),
            "event_recall":round(match/len(EXPECTED),4),
            "expected":EXPECTED,"actual":actual,"warnings":result["warnings"],
            "fully_exact":truth==found,"needs_review":result["needs_review"]}
    print("NOTA_PDF_BENCHMARK "+json.dumps(report,ensure_ascii=True),flush=True)
    assert result["needs_review"] and result["confidence"]=="low"
    if not actual:
        raise RuntimeError("Optical engine returned no notes")
    # Do not fail execution merely for a recognition error: benchmark reports
    # actual accuracy and must not be mistaken for a passing accuracy gate.

if __name__=="__main__":
    main()
