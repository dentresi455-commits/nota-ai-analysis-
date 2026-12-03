"""Conservative detection of independent pitch components, not chord correctness.
Uses two disjoint stable frames and rejects peaks explained by harmonics.
Never treats absence of a second candidate as proof of monophony.
"""
import math
import numpy as np
from scipy.signal import find_peaks

def _frame_candidates(frame, rate):
    n=len(frame)
    if n<round(.075*rate) or np.sqrt(np.mean(frame**2))<.012:return None
    nfft=1 << int(math.ceil(math.log2(max(n*4,8192))))
    spec=np.abs(np.fft.rfft((frame-frame.mean())*np.hanning(n),n=nfft))
    peaks,_=find_peaks(spec)
    top=float(spec.max())
    if top<=0:return None
    peaks=peaks[(peaks*rate/nfft>=75)&(peaks*rate/nfft<=3500)&(spec[peaks]>=.045*top)]
    if not len(peaks):return None
    values=[]
    for p in peaks:
        l,c,r=map(float,spec[p-1:p+2]);d=l-2*c+r
        offset=max(-.5,min(.5,.5*(l-r)/d)) if d<0 else 0.
        values.append(((p+offset)*rate/nfft,c/top))
    def harmonic(f,base):
        k=round(f/base)
        return 1<=k<=12 and abs(f-k*base)<=max(4.5, k*base*.018)
    fundamentals=[]
    for f,a in sorted(values):
        if not 75<=f<=1100 or a<.18:continue
        if any(harmonic(f,b) for b,_ in fundamentals):continue
        midi=69+12*math.log2(f/440)
        if abs(midi-round(midi))>.42:continue
        fundamentals.append((f,a))
    if not fundamentals or len(fundamentals)>2:return None
    if len(fundamentals)==2:
        first,second=fundamentals[0][0],fundamentals[1][0]
        if not any(abs(f-k*second)<=max(5,k*second*.018) and a>=.06 and not harmonic(f,first) for f,a in values for k in (2,3)):
            return None
    return sorted(round(69+12*math.log2(f/440)) for f,_ in fundamentals)

def inspect_events(samples,rate,events,*,offset=0.,core_start=0.,core_end=None,max_events=256):
    result=[];win=round(.08*rate);margin=round(.015*rate)
    if core_end is None:core_end=offset+len(samples)/rate
    for e in events[:max_events]:
        t=offset+float(e['start']);end=t+float(e['duration'])
        if t<core_start-.001 or end>core_end+.001:continue
        a=max(0,round(float(e['start'])*rate)+margin);b=min(len(samples),round((float(e['start'])+float(e['duration']))*rate)-margin)
        if b-a<2*win:continue
        left=_frame_candidates(samples[a:a+win],rate);right=_frame_candidates(samples[b-win:b],rate)
        if left is None or right is None or left!=right:continue
        result.append({'start_seconds':round(t,3),'duration_seconds':round(end-t,3),'candidate_midi':left,'independent_pair':len(left)==2})
    return result

def inspect_windows(samples,rate,*,offset=0.,core_start=0.,core_end=None,deadline=None,max_windows=150):
    import time
    if core_end is None:core_end=offset+len(samples)/rate
    # Non-overlapping 200 ms intervals: counts are observations, not note count.
    n=round(.2*rate);start=max(0,round((core_start-offset)*rate));stop=min(len(samples),round((core_end-offset)*rate));result=[];attempted=0
    for i in range(start,stop-n+1,n):
        if attempted>=max_windows or (deadline is not None and time.monotonic()>deadline-2):break
        attempted+=1
        result.extend(inspect_events(samples[i:i+n],rate,[{'start':0.,'duration':n/rate}],offset=offset+i/rate,core_start=core_start,core_end=core_end,max_events=1))
    return attempted,result

def summarize(events,attempted=None):
    pairs=[e for e in events if e['independent_pair']]
    # Keep pairs separately: a long monophonic introduction must not hide later chords.
    pair_samples=pairs if len(pairs)<=256 else [pairs[round(i*(len(pairs)-1)/255)] for i in range(256)]
    return {'method':'two_disjoint_spectral_frames_harmonic_rejection_v1','windows_attempted':attempted,'stable_observed_windows':len(events),'independent_pair_candidates':len(pairs),'single_component_observations':len(events)-len(pairs),'sample_windows':events[:32],'pair_sample_windows':pair_samples,'pair_samples_truncated':len(pairs)>len(pair_samples),'scope':'audio_only_estimate_not_verified_polyphony'}
