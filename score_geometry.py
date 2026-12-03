"""Bounded geometric evidence for photographed printed music.
This is a structural inspection, NOT pitch transcription or grading.
No clef/key, MIDI, duration, or note correctness is inferred.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np
from PIL import Image


def inspect_image(image):
    im=image.convert('L'); scale=min(1.,1600/max(im.size))
    if scale<1:im=im.resize(tuple(max(1,round(x*scale)) for x in im.size),Image.Resampling.LANCZOS)
    g=np.asarray(im); h,w=g.shape
    if min(h,w)<250:return None
    ink=cv.adaptiveThreshold(g,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,31,13)
    if not .001<=float(np.count_nonzero(ink)/ink.size)<=.20:return None
    segments=[]
    for frac,gap in ((.22,.013),(.20,.017),(.27,.016)):
        found=cv.HoughLinesP(ink,1,np.pi/1800,max(65,round(w*.065)),minLineLength=max(90,int(w*frac)),maxLineGap=max(12,int(w*gap)))
        if found is not None:
            if len(found)>2000:return None
            segments.extend(found.reshape(-1,4))
    if not segments:return None
    a=[]
    for x1,y1,x2,y2 in segments:
        if x2<x1:x1,x2,y1,y2=x2,x1,y2,y1
        if x2-x1<w*.24 or abs(y2-y1)>.055*(x2-x1):continue
        m=float(y2-y1)/(x2-x1);y=float(y1)+(w/2-x1)*m
        a.append((y,m,int(x1),int(x2)))
    a.sort(); clusters=[]
    for q in a:
        if not clusters or q[0]-np.average([z[0] for z in clusters[-1]],weights=[z[3]-z[2] for z in clusters[-1]])>max(2.,w*.0021):clusters.append([q])
        else:clusters[-1].append(q)
    rows=[]
    for c in clusters:
        weights=np.array([q[3]-q[2] for q in c]); m=np.average([q[1] for q in c],weights=weights);y=np.average([q[0] for q in c],weights=weights)
        lo=min(q[2] for q in c);hi=max(q[3] for q in c)
        if hi-lo>=w*.34:rows.append((float(y),float(m),lo,hi))
    candidates=[]
    positions=np.array([q[0] for q in rows])
    for i,r in enumerate(rows):
        for j in range(i+1,min(len(rows),i+5)):
            spacing=positions[j]-positions[i]
            if not 5<=spacing<=35:continue
            ids=[i,j]
            for k in range(2,5):
                target=positions[i]+k*spacing
                choices=np.flatnonzero(abs(positions-target)<=.30*spacing)
                choices=[int(x) for x in choices if x>ids[-1]]
                if not choices:break
                ids.append(min(choices,key=lambda x:abs(positions[x]-target)))
            if len(ids)!=5:continue
            rr=[rows[k] for k in ids]; dy=np.diff([x[0] for x in rr]);s=float(np.median(dy))
            if max(abs(dy-s))>.25*s:continue
            slopes=[q[1] for q in rr]
            if max(slopes)-min(slopes)>.022:continue
            if min(q[3] for q in rr)-max(q[2] for q in rr)<w*.32:continue
            error=float(np.mean(abs(dy-s))/s);coverage=float(np.mean([(q[3]-q[2])/w for q in rr]));candidates.append((error-.15*coverage,rr,s))
    for i in range(len(rows)-4):
        rr=rows[i:i+5];dy=np.diff([x[0] for x in rr]);s=float(np.median(dy))
        if not 5<=s<=35 or max(abs(dy-s))>.25*s:continue
        if max(q[1] for q in rr)-min(q[1] for q in rr)>.022:continue
        if min(q[3] for q in rr)-max(q[2] for q in rr)<w*.30:continue
        error=float(np.mean(abs(dy-s))/s);coverage=float(np.mean([(q[3]-q[2])/w for q in rr]));candidates.append((error-.15*coverage,rr,s))
    groups=[]
    for _,r,s in sorted(candidates,key=lambda x:x[0]):
        if any(not(r[-1][0]+s<q[0][0] or r[0][0]>q[-1][0]+s) for q in groups):continue
        groups.append(r)
    groups.sort(key=lambda r:r[0][0])
    if not groups:return None
    details=[]
    for i,r in enumerate(groups[:12],1):
        yy=np.array([x[0] for x in r]);s=float(np.median(np.diff(yy)));m=float(np.median([x[1] for x in r]));up=3; S=s*up
        xx=np.arange(w,dtype='float32'); dy=np.arange(-4*s,8*s,1/up,dtype='float32');mx,my=np.meshgrid(xx,dy);my+=yy[0]+(xx-w/2)*m
        crop=cv.remap(g,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=255)
        crop=cv.resize(crop,None,fx=up,fy=1,interpolation=cv.INTER_CUBIC)
        B=cv.adaptiveThreshold(crop,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,61,12)
        horiz=cv.morphologyEx(B,cv.MORPH_OPEN,np.ones((1,int(S*4)),np.uint8)); V=cv.morphologyEx(B,cv.MORPH_OPEN,np.ones((max(3,int(S*1.8)),1),np.uint8))
        z=B.copy();z[horiz>0]=0
        z=cv.morphologyEx(z,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,max(3,round(S*.28)))))
        heads=cv.morphologyEx(z,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(max(3,round(S*.55)),max(3,round(S*.38)))))
        _,_,vs,vcent=cv.connectedComponentsWithStats(V)
        stems=[]
        for (sx,sy,sw,sh,sa),(scx,scy) in zip(vs[1:],vcent[1:]):
            if not (.06*S<=sw<=.46*S and 2.3*S<=sh<=9*S):continue
            # A candidate beam needs horizontal ink outside staff-line bands.
            beam=False
            for ey in (sy,sy+sh-1):
                if min(abs(ey-(4+j)*S) for j in range(5))<.27*S:continue
                ya=max(0,int(ey-.28*S));yb=min(B.shape[0],int(ey+.28*S)+1);xa=max(0,int(scx-1.8*S));xb=min(B.shape[1],int(scx+1.8*S)+1)
                if np.max(np.count_nonzero(B[ya:yb,xa:xb],axis=1),initial=0)>=1.6*S:beam=True
            if beam:stems.append((float(scx),int(sy),int(sy+sh)))
        _,_,st,ct=cv.connectedComponentsWithStats(heads)
        by_stem={}
        # Restrict observations to the supported line span, not clef/key symbols at the margin.
        x_lo=float(np.median([q[2] for q in r]))*up; x_hi=float(np.median([q[3] for q in r]))*up
        for (x0,y0,ww,hh,area),(cx,cy) in zip(st[1:],ct[1:]):
            if not (x_lo<=cx<=x_hi and .65*S<=ww<=1.65*S and .40*S<=hh<=1.4*S and .22*S*S<=area<=1.4*S*S and 2.5*S<cy<9.2*S):continue
            poss=[(abs(cx-x),j) for j,(x,y1,y2) in enumerate(stems) if .16*S<=abs(cx-x)<=.83*S and y1-.55*S<=cy<=y2+.55*S]
            if not poss:continue
            j=min(poss)[1];by_stem.setdefault(j,[]).append((float(cx),float(cy)))
        # Multiple candidate heads on the SAME side of a stem and separated in height.
        pair_count=0
        for j,head in by_stem.items():
            x=stems[j][0]
            if any((a[0]-x)*(b[0]-x)>0 and .68*S<=abs(a[1]-b[1])<=4.5*S for a in head for b in head):pair_count+=1
        details.append({'system':i,'five_line_spacing_px':round(s,1),'slope_degrees':round(float(np.degrees(np.arctan(m))),2),'beam_supported_stem_candidates':len(stems),'multiple_head_candidates':pair_count})
    return {'kind':'geometric_observations_only','staff_systems_detected':len(details),'systems':details,'multiple_head_candidates':sum(d['multiple_head_candidates'] for d in details),'pitch_transcription_verified':False,'limitations':['No clef or key signature verified','Candidate counts are not a note count','No MIDI or score comparison from this inspection']}


def inspect_first_page(pdf_bytes):
    import fitz
    with fitz.open(stream=pdf_bytes,filetype='pdf') as doc:
        if doc.needs_pass or not len(doc):return None
        p=doc[0]; s=min(2.25,1600/max(p.rect.width,p.rect.height));pix=p.get_pixmap(matrix=fitz.Matrix(s,s),alpha=False,colorspace=fitz.csRGB)
        image=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        try:
            result=inspect_image(image)
            if result:result.update(pages_inspected=1,total_pages=len(doc))
            return result
        finally:image.close()
