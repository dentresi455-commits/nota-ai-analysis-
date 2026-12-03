"""Review-only comparison of simultaneous pitch sets against structured notation.
Requires explicit BPM and unambiguous timing anchors; never infers a final grade.
A spectral window is not an attack or a complete note duration.
"""
import math

def compare_windows(score,audio,bpm):
    if score.get("omr_engine")!="musicxml_no_ai" or score.get("incomplete"):
        return None
    if set(score.get("warnings") or [])-{"polyphony"}:return None
    if type(bpm) not in (int,float) or not math.isfinite(bpm) or not 20<=bpm<=300:
        return None
    seconds=60/bpm
    # Use a sweep over score boundaries rather than treating chord noteheads as sequential.
    changes={}
    for e in score.get("events",[]):
        start=e["onset_beats"]*seconds;end=start+e["duration_beats"]*seconds
        changes.setdefault(round(start,5),[]).append((1,e["midi"]))
        changes.setdefault(round(end,5),[]).append((-1,e["midi"]))
    active={};last=None;spans=[]
    for t in sorted(changes):
        if last is not None and t-last>=.19 and sum(active.values())==2 and len(active)==2:
            pitches=tuple(sorted(active))
            if spans and spans[-1][2]==pitches and abs(spans[-1][1]-last)<.00001:
                spans[-1]=(spans[-1][0],t,pitches)
            else:spans.append((last,t,pitches))
        for delta,n in changes[t]:
            active[n]=active.get(n,0)+delta
            if not active[n]:active.pop(n)
        last=t
    unique={}
    for a,b,p in spans:unique.setdefault(p,[]).append((a,b))
    evidence=audio.get("polyphonic_observations") or {}
    observations=evidence.get("pair_sample_windows",evidence.get("sample_windows")) or []
    windows=[]
    for w in observations[:256]:
        if not w.get("independent_pair"):continue
        p=tuple(sorted(w.get("candidate_midi") or []));a=w.get("start_seconds");d=w.get("duration_seconds")
        if len(p)!=2 or len(set(p))!=2 or any(type(n) is not int or not 21<=n<=108 for n in p):continue
        if type(a) not in (int,float) or type(d) not in (int,float) or not math.isfinite(a) or not math.isfinite(d) or a<0 or not .16<=d<=.25:continue
        windows.append((a,a+d,p))
    lower=-float("inf");upper=float("inf");anchors=set()
    for a,b,p in windows:
        if len(unique.get(p,[]))!=1:continue
        r,s=unique[p][0]
        lower=max(lower,b-s);upper=min(upper,a-r);anchors.add(p)
    if len(anchors)<3 or lower>upper or upper-lower>.5:return None
    anchor_spans=[unique[p][0] for p in anchors]
    if max(x[0] for x in anchor_spans)-min(x[0] for x in anchor_spans)<2*seconds:return None
    # Restrict comparisons to the interval supported by the anchors. A window must
    # belong to the same written chord for every plausible time offset.
    coverage_start=min(x[0] for x in anchor_spans);coverage_end=max(x[1] for x in anchor_spans)
    matched=0;possible=[];compared=0
    for a,b,p in windows:
        candidates=[(r,s,q) for r,s,q in spans if coverage_start<=r and s<=coverage_end and a>=r+upper-.00001 and b<=s+lower+.00001]
        if len(candidates)!=1:continue
        r,s,q=candidates[0];compared+=1
        if p==q:matched+=1
        else:possible.append({"audio_time_seconds":round(a,3),"expected_midi":list(q),"observed_midi":list(p),"status":"review_required"})
    if not compared:return None
    return {"status":"review_only","scope":"stable_two_pitch_windows_only","anchor_pair_count":len(anchors),
            "compared_windows":compared,"matching_windows":matched,"possible_difference_windows":len(possible),
            "possible_differences":possible[:32],"offset_seconds_range":[round(lower,3),round(upper,3)],
            "bpm_used":bpm,"professional_score_100":None,
            "limitations":["Not note attacks or note counts","Unobserved, short, unstable and harmonic-related pitches are not graded","Constant supplied BPM assumed; no independent voice duration or full performance grade"]}
