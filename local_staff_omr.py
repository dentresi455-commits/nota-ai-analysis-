"""Conservative provider-independent reader for clear treble staff quarter notes.
Never assumes a clef/key from the audio, and never returns a final grade.
Unsupported notation is rejected rather than guessed. Pitch-only estimates.
"""
from __future__ import annotations
import cv2
import numpy as np

_CLEF='006000f001f001f0039803180318031802380230027003f003e007e00fc01f803f807c807880f0f8e3fce7fec74fc647c663c6236623212310360c3c03f00010001800180f081f881f881f180e3007e0'
_FOUR='01f801f803f803f807f807f80ff80f781e781e783c783c7830787078f078ffffffffffffffffffff0078007800780078'

def _template(hex_rows):
    return np.array([[(int(hex_rows[i:i+4],16)>>(15-k))&1 for k in range(16)] for i in range(0,len(hex_rows),4)],np.uint8)


def _shape(img,template,threshold=.25):
    ref=_template(template)
    resized=cv2.resize(img.astype(np.float32),(16,ref.shape[0]),interpolation=cv2.INTER_AREA)>threshold
    return float(np.count_nonzero(resized & ref)/max(1,np.count_nonzero(resized | ref)))


def _read_simple_staff(image):
    """Return pitches for one recognized simple printed staff, or None.
    Explicitly excludes accidentals, key signatures, polyphony, rests, beams,
    hollow noteheads, ledger notes and unrecognized symbols. Does not read rhythm.
    """
    gray=np.asarray(image.convert('L'))
    h,w=gray.shape
    if h<120 or w<250 or h*w>2500000:return None
    ink=(gray<160).astype(np.uint8)
    lines=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(45,w//6)),np.uint8))
    occupied=np.flatnonzero(lines.sum(axis=1)>w*.40)
    if not occupied.size:return None
    row_groups=np.split(occupied,np.flatnonzero(np.diff(occupied)>1)+1)
    if len(row_groups)!=5:return None
    rows=np.array([float(np.mean(g)) for g in row_groups]);s=float(np.median(np.diff(rows)))
    if not 9<=s<=60 or any(abs(d-s)>s*.08 for d in np.diff(rows)) or any(len(g)>s*.2 for g in row_groups):return None
    lefts=[];rights=[]
    for g in row_groups:
        xx=np.flatnonzero(lines[g].any(axis=0))
        if not xx.size:return None
        lefts.append(int(xx[0]));rights.append(int(xx[-1]))
    left=int(np.median(lefts));right=int(np.median(rights))
    if max(lefts)-min(lefts)>s*.4 or max(rights)-min(rights)>s*.4:return None
    if right-left<12*s:return None
    top=max(0,int(rows[0]-2.7*s));bottom=min(h,int(rows[-1]+2.7*s)+1)
    if bottom-top<8*s:return None
    z=ink[top:bottom].copy();z[lines[top:bottom]>0]=0
    z[:,:max(0,int(left-s*.4))]=0;z[:,min(w,int(right+s*.4)+1):]=0
    z=cv2.morphologyEx(z,cv2.MORPH_CLOSE,np.ones((max(3,int(s*.2)),1),np.uint8))
    _,lab,stats,_=cv2.connectedComponentsWithStats(z)
    components=[(i,int(x),int(y),int(ww),int(hh),int(area)) for i,(x,y,ww,hh,area) in enumerate(stats[1:],1) if area>=max(5,s*s*.035)]
    clefs=[]
    for i,x,y,ww,hh,area in components:
        if left-s*.3<=x<=left+2*s and 1.1*s<=ww<=3.1*s and 4.9*s<=hh<=7*s and rows[0]-1.6*s<=y+top<=rows[0]+.15*s:
            if _shape((lab[y:y+hh,x:x+ww]==i).astype(np.uint8),_CLEF)>=.78:clefs.append((i,x,y,ww,hh,area))
    if len(clefs)!=1:return None
    ci,cx,cy,cw,ch,ca=clefs[0];ce=cx+cw
    mask=cv2.morphologyEx(z,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,round(s*.6)),max(3,round(s*.38)))))
    _,_,heads,centers=cv2.connectedComponentsWithStats(mask)
    candidates=[];used=set()
    for (x,y,ww,hh,area),(mx,my) in zip(heads[1:],centers[1:]):
        if mx<=ce+s*.2:continue
        if not (.82*s<=ww<=1.6*s and .55*s<=hh<=1.2*s and .40*s*s<=area<=1.2*s*s):continue
        step=int(round((rows[-1]-(my+top))/(s/2)))
        if not -1<=step<=9 or abs(my+top-(rows[-1]-step*s/2))>.14*s:continue
        label=int(lab[int(round(my)),int(round(mx))]);component=next((q for q in components if q[0]==label),None)
        if not component:return None
        _,bx,by,bw,bh,ba=component
        if label in used or not 2.45*s<=bh<=4.5*s or not .9*s<=bw<=1.8*s:return None
        cm=(lab[by:by+bh,bx:bx+bw]==label)
        rr=np.arange(by,by+bh);stem=cm[np.abs(rr-my)>.65*s]
        if stem.shape[0]<1.4*s:return None
        sx=np.flatnonzero(stem.any(axis=0))
        if not sx.size or sx[-1]-sx[0]+1>.30*s:return None
        if abs(mx-(bx+float(np.mean(sx))))<.25*s:return None
        yi=int(round(my));xi=int(round(mx));radius=max(1,int(s*.13))
        if z[max(0,yi-radius):yi+radius+1,max(0,xi-radius):xi+radius+1].mean()<.75:return None
        midi=[62,64,65,67,69,71,72,74,76,77,79][step+1]
        candidates.append((float(mx),midi,label));used.add(label)
    candidates.sort()
    if len(candidates)<4 or len(candidates)>128:return None
    if any(b[0]-a[0]<.95*s for a,b in zip(candidates,candidates[1:])):return None
    first=candidates[0][0];digits=[];bars=[]
    for i,x,y,ww,hh,area in components:
        if i==ci or i in used:continue
        if (ww<=.25*s or (x>right-.6*s and ww<=.4*s)) and 3.7*s<=hh<=4.4*s and abs(y+top-rows[0])<=.22*s:
            bars.append(x);continue
        if ce<x<first-s*.55 and .8*s<=ww<=1.6*s and 1.15*s<=hh<=1.9*s and _shape((lab[y:y+hh,x:x+ww]==i).astype(np.uint8),_FOUR,.35)>=.78:
            digits.append((x+ww/2,y+hh/2+top));continue
        if x<ce and y+top>rows[-1]+1.8*s and hh<.7*s and ww<.6*s:continue
        return None
    if digits:
        if len(digits)!=2:return None
        digits.sort(key=lambda q:q[1]);a,b=digits
        if abs(a[0]-b[0])>.25*s or abs(a[1]-(rows[0]+s))>.50*s or abs(b[1]-(rows[0]+3*s))>.50*s:return None
    return [p for _,p,_ in candidates]


def read_simple_staff(image):
    # Multiple independently resampled views must agree; disagreements fail closed.
    gray=np.asarray(image.convert('L'))
    h,w=gray.shape
    if h*w>2500000 or h<120 or w<250:return None
    ink=(gray<160).astype(np.uint8)
    lines=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(45,w//6)),np.uint8))
    occupied=np.flatnonzero(lines.sum(axis=1)>w*.40)
    if not occupied.size:return None
    groups=np.split(occupied,np.flatnonzero(np.diff(occupied)>1)+1)
    if len(groups)!=5:return None
    spacing=float(np.median(np.diff([np.mean(g) for g in groups])))
    if not 9<=spacing<=60:return None
    from PIL import Image
    results=[]
    for target in (28,35,18.2):
        factor=target/spacing
        nw,nh=round(w*factor),round(h*factor)
        if not 250<=nw<=2600 or nh<120 or nw*nh>2500000:continue
        result=_read_simple_staff(image.resize((nw,nh),Image.Resampling.LANCZOS))
        if result is not None:results.append(result)
    if len(results)<2 or any(x!=results[0] for x in results[1:]):return None
    return results[0]
