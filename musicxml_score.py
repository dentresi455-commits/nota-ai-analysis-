"""Read exact written pitch and duration from a bounded MusicXML part.
Structured scores only: no inference from pixels or audio.
"""
from fractions import Fraction
import re
from xml.etree import ElementTree as ET

_STEPS = dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)

def read_musicxml(raw):
    if not raw or len(raw)>8*1024*1024:
        raise ValueError("musicxml_size_limit")
    # Accept the common external MusicXML declaration without loading a DTD.
    # Reject internal subsets/entities and non-UTF-8 encodings.
    text=raw.decode("utf-8-sig")
    text=re.sub(r'<!DOCTYPE\s+score-partwise\s+(?:PUBLIC\s+"[^"<>\[\]]*"\s+"[^"<>\[\]]*"|SYSTEM\s+"[^"<>\[\]]*")\s*>', "", text, count=1)
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise ValueError("musicxml_dtd_not_supported")
    root=ET.fromstring(text)
    for node in root.iter():
        node.tag=node.tag.rsplit("}",1)[-1]
    if root.tag!="score-partwise":
        raise ValueError("musicxml_score_partwise_required")
    parts=root.findall("part")
    if len(parts)!=1:
        raise ValueError("musicxml_select_one_part")
    events=[]; ties={}; offset=Fraction(0); div=1; warnings=set();bar=0
    def integer(node,path,default=None):
        v=node.findtext(path)
        if v is None and default is not None:return default
        return int(v)
    for bar,measure in enumerate(parts[0].findall("measure"),1):
        cursor=Fraction(0); end=Fraction(0); last_start=None
        for element in measure:
            tag=element.tag
            if tag=="attributes":
                div=integer(element,"divisions",div)
                if not 1<=div<=100000:raise ValueError("musicxml_invalid_divisions")
                if element.find("transpose") is not None:warnings.add("written_pitch_transposition_unverified")
            elif tag in ("backup","forward"):
                duration=Fraction(integer(element,"duration"),div)
                if duration<0:raise ValueError("musicxml_invalid_duration")
                cursor+=duration if tag=="forward" else -duration
                if cursor<0:raise ValueError("musicxml_invalid_backup")
                end=max(end,cursor);last_start=None
            elif tag=="barline":
                if element.find("repeat") is not None or element.find("ending") is not None:warnings.add("repeat_structure")
            elif tag=="note":
                if element.find("grace") is not None:
                    warnings.add("grace_notes_unmeasured");continue
                duration=Fraction(integer(element,"duration"),div)
                if not 0<duration<=32:raise ValueError("musicxml_invalid_duration")
                chord=element.find("chord") is not None
                if chord and last_start is None:raise ValueError("musicxml_chord_without_anchor")
                start=last_start if chord else cursor
                if not chord:cursor+=duration;last_start=start
                end=max(end,start+duration,cursor)
                if element.find("rest") is not None:continue
                pitch=element.find("pitch")
                if pitch is None:raise ValueError("musicxml_unpitched_not_supported")
                step=pitch.findtext("step");octave=integer(pitch,"octave")
                alter=Fraction(pitch.findtext("alter","0"))
                if alter.denominator!=1 or abs(alter)>2:raise ValueError("musicxml_microtonal_not_supported")
                midi=(octave+1)*12+_STEPS[step]+int(alter)
                if not 21<=midi<=108:raise ValueError("musicxml_pitch_out_of_range")
                voice=element.findtext("voice","1");staff=element.findtext("staff","1")
                key=(voice,staff,midi);kinds={t.get("type") for t in element.findall("tie")}
                start+=offset
                if "stop" in kinds:
                    old=ties.get(key)
                    if old is None or old["onset_beats"]+old["duration_beats"]!=start:
                        warnings.add("unresolved_tie")
                    else:
                        old["duration_beats"]+=duration
                        if "start" not in kinds:ties.pop(key,None)
                        continue
                event={"midi":midi,"onset_beats":start,"duration_beats":duration,"bar":bar,
                       "voice":voice,"staff":staff,"written_pitch":step+({-2:"bb",-1:"b",0:"",1:"#",2:"##"}[int(alter)])+str(octave)}
                events.append(event)
                if len(events)>12000:raise ValueError("musicxml_note_limit")
                if "start" in kinds:ties[key]=event
        offset+=end
        if offset>100000:raise ValueError("musicxml_duration_limit")
    if not events:raise ValueError("musicxml_no_pitched_notes")
    if ties:warnings.add("unresolved_tie")
    events.sort(key=lambda e:(e["onset_beats"],e["midi"],e["voice"],e["staff"]))
    polyphonic=any(a["onset_beats"]+a["duration_beats"]>b["onset_beats"] for a,b in zip(events,events[1:]))
    if polyphonic:warnings.add("polyphony")
    for e in events:
        for k in ("onset_beats","duration_beats"):e[k]=round(float(e[k]),6)
    return {"notes":[e["midi"] for e in events],"events":events,"confidence":"high" if not warnings else "low",
            "timing_status":"written_musicxml","transcription_status":"structured_written_score",
            "needs_review":bool(warnings),"warnings":sorted(warnings),"incomplete":bool(warnings-{"polyphony"}),
            "omr_engine":"musicxml_no_ai","staff_system_count":None,"measure_count":bar}
