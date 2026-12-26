"""Tes gerak Kognexia Bot: lompat masuk, lambai, tunjuk, jempol (1080x1920, 30 fps).
Badan diambil utuh dari sumber/depan_a.jpg agar sambungan dan cahayanya konsisten.
python3 rig/gerak.py            -> video
python3 rig/gerak.py 20,90,140  -> sheet.jpg untuk cek"""
import os, sys, subprocess, cv2, numpy as np
from key import key
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
W,H,FPS,N=1080,1920,30,240
src=key(os.path.join(B,'sumber','depan_a.jpg'))
def mask(poly):
    m=np.zeros(src.shape[:2],np.uint8); cv2.fillPoly(m,[np.array(poly,np.int32)],255); return cv2.GaussianBlur(m,(3,3),0)
def cut(m):
    o=src.copy(); o[...,3]=(o[...,3].astype(int)*m//255).astype(np.uint8); return o
def clean(o):   # buang serpihan tipis di tepi potongan
    a=cv2.morphologyEx(o[...,3],cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))); o[...,3]=np.minimum(o[...,3],a); return o
def mir(p): return [(864-x,y) for x,y in p]
UP=[(312,578),(250,586),(190,620),(198,645),(262,708),(280,698),(290,660),(300,620)]
LOW=[(190,622),(268,702),(255,745),(205,790),(190,880),(40,880),(40,735),(100,700),(180,625)]
FORE=[(190,622),(268,702),(236,736),(196,750),(105,722),(110,698),(180,625)]
LEG=[(292,842),(345,846),(400,872),(416,905),(416,1100),(185,1100),(185,1000),(245,950)]
side={}
for s,f in ((-1,lambda p:p),(1,mir)):
    side[s]=dict(up=clean(cut(mask(f(UP)))),low=cut(mask(f(LOW))),fore=clean(cut(mask(f(FORE)))),leg=cut(mask(f(LEG))))
rest=mask([(270,505),(594,505),(596,580),(566,610),(562,660),(590,735),(588,820),(562,845),(556,868),(500,884),(432,890),(364,884),(308,868),(302,845),(276,820),(274,735),(302,660),(298,610),(268,580)])
for x in (298,566): cv2.circle(rest,(x,625),34,255,-1)      # bahu tetap menutup sambungan
torso=cut(rest)
hm=np.zeros(src.shape[:2],np.uint8); hm[:516]=255; head=cut(hm)
# layar wajah: mata dipisah supaya bisa berkedip
c=head[...,:3].astype(int); eyes=((c[...,0]>150)&(c[...,1]>130)&(c[...,2]<120)).astype(np.uint8)
yy,xx=np.indices(eyes.shape); eyes&=((yy>270)&(yy<400)&(xx>280)&(xx<590)).astype(np.uint8)
em=cv2.dilate(eyes,np.ones((11,11),np.uint8))
noeye=head.copy(); noeye[...,:3]=cv2.inpaint(head[...,:3],em,7,cv2.INPAINT_TELEA)
eyel=head.copy(); eyel[...,3]=np.where(em>0,head[...,3],0)
eyc=float(np.mean(np.where(eyes.any(1))[0]))
def headimg(bl):
    if bl<0.03: return head
    e=cv2.warpAffine(eyel,np.float32([[1,0,0],[0,max(.08,1-bl),eyc*bl]]),(864,1152))
    a=e[...,3:]/255.; o=noeye.copy(); o[...,:3]=(e[...,:3]*a+o[...,:3]*(1-a)).astype(np.uint8); return o
def part_png(n): return cv2.imread(os.path.join(B,'bagian',n+'.png'),-1)
openh,point,thumb=part_png('tangan_buka_ka'),part_png('tunjuk'),cv2.flip(part_png('jempol'),1)

def T(x,y): return np.array([[1,0,x],[0,1,y],[0,0,1]],float)
def R(d):
    a=np.radians(d); c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def K(x,y): return np.diag([x,y,1.0])
def about(p,M): return T(*p)@M@T(-p[0],-p[1])
def draw(cv,img,M):
    ys,xs=np.where(img[...,3]>0); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    img=img[y0:y1,x0:x1]; M=M@T(x0,y0); h,w=img.shape[:2]
    q=(M@np.array([[0,w,w,0],[0,0,h,h],[1,1,1,1]]))[:2]
    a0,b0=np.maximum(np.floor(q.min(1)).astype(int),0); a1,b1=np.minimum(np.ceil(q.max(1)).astype(int),(W,H))
    if a1<=a0 or b1<=b0: return
    p=img.astype(np.float32); p[...,:3]*=p[...,3:]/255.
    p=cv2.warpAffine(p,(T(-a0,-b0)@M)[:2].astype(np.float32),(a1-a0,b1-b0),flags=cv2.INTER_CUBIC)
    al=np.clip(p[...,3:],0,255)/255.; roi=cv[b0:b1,a0:a1]; roi[:]=np.clip(p[...,:3]+roi*(1-al),0,255)

# ---- gerak: setiap nilai mengejar target lewat pegas, jadi tidak ada gerak patah
def spring(keys,freq=2.2,zeta=0.78):
    out=[];x=keys[0][1];v=0;w=2*np.pi*freq
    for f in range(N):
        tgt=[val for t,val in keys if t<=f][-1]
        for _ in range(8):
            dt=1/FPS/8; v+=(w*w*(tgt-x)-2*zeta*w*v)*dt; x+=v*dt
        out.append(x)
    return np.array(out)
# bahu (s) dan siku (e): derajat naik dari posisi santai
Rs=spring([(0,0),(70,-8),(76,30),(132,38),(176,0)])
Re=spring([(0,0),(70,-10),(79,78),(130,8),(176,0)],2.4,0.7)
Ls=spring([(0,0),(178,-8),(184,-4)])
Le=spring([(0,0),(178,-12),(185,92)],2.4,0.68)
tilt=spring([(0,0),(76,4),(132,-3),(178,3),(215,0)],1.4,0.8)
lookx=spring([(0,0),(130,9),(174,0),(184,-7),(215,0)],2.5,0.9)
HOPS=[(8,26,-620,-300),(34,54,-300,0)]
def body(f):
    """posisi x, tinggi lompatan, squash"""
    x=HOPS[0][2]; lift=0.0; sq=0.0
    for a,b,x0,x1 in HOPS:
        if f>=a:
            t=min((f-a)/(b-a),1); x=x0+(x1-x0)*t
            if t<1: lift=150*4*t*(1-t); sq=-0.05*abs(1-2*t)
        if a-7<=f<a: sq=0.11*np.sin((f-(a-7))/7*np.pi/2)
        if b<=f<b+14: k=f-b; sq=0.13*np.exp(-k/4)*np.cos(k*0.62)
    return x,lift,sq
bg=np.zeros((H,W,3),np.uint8)
for y in range(H): t=y/H; bg[y]=(int(92-40*t),int(45-25*t),int(48-22*t))
cv2.rectangle(bg,(0,1590),(W,H),(62,30,38),-1)
S=1.25; BASE=T(540-432*S,1600-1070*S)@K(S,S)
def frame(f):
    cv=bg.copy(); x,lift,sq=body(f)
    _,l2,s2=body(max(f-3,0))
    br=np.sin(f/FPS*2*np.pi*0.45)
    ov=cv.copy(); k=1-lift/400; cv2.ellipse(ov,(int(540+x*S),1598),(int(230*k*S),int(28*k)),0,0,360,(28,12,18),-1)
    cv=cv2.addWeighted(ov,.55,cv,.45,0)
    G=BASE@T(x,-lift)@about((432,1070),K(1+sq*0.7,1-sq))       # seluruh badan
    U=G@T(0,br*3)@about((432,840),R(tilt[f]*0.35))             # badan atas bernapas
    tuck=lift/150
    for s in (-1,1):
        draw(cv,side[s]['leg'],G@T(-s*0,-tuck*14)@about((432+s*80,850),R(-s*tuck*9)))
    draw(cv,torso,U)
    flap=tuck*30-s2*90                                          # lengan menyusul gerak badan
    wave=np.clip((f-84)/8,0,1)*np.clip((126-f)/8,0,1)*20*np.sin((f-84)/16*2*np.pi)
    front=[]
    for s in (-1,1):
        sh=(Rs[f] if s>0 else Ls[f])+flap*0.6+br*1.5
        el=(Re[f]+wave if s>0 else Le[f])+flap*0.5+br*2
        P=(432+s*142,628); E=(432+s*212,668); Wp=(432+s*282,748)
        A=U@about(P,R(-s*sh)); Bm=A@about(E,R(-s*el))
        mode=('open' if 76<=f<131 else 'point' if 131<=f<178 else 'rest') if s>0 else ('thumb' if f>=183 else 'rest')
        front.append((s,A,Bm,E,Wp,mode))
    def lengan(s,A,Bm,E,Wp,mode):
        draw(cv,side[s]['up'],A)
        if mode=='rest': draw(cv,side[s]['low'],Bm); return
        d=np.degrees(np.arctan2(Wp[1]-E[1],Wp[0]-E[0]))
        if mode=='open': draw(cv,openh,Bm@T(Wp[0]-6*s,Wp[1]-6)@R(d+90)@T(-62,-126))
        elif mode=='point': draw(cv,point,Bm@T(Wp[0]-14,Wp[1]-14)@R(d)@T(-14,-52))
        else:
            wx,wy=(Bm@[Wp[0]+8,Wp[1]-10,1])[:2]                 # jempol selalu tegak
            draw(cv,thumb,T(wx,wy)@K(S*1.08,S*1.08)@T(-82,-80))
        draw(cv,side[s]['fore'],Bm)
    for q in front:
        if q[0]<0 or not 74<=f<131: lengan(*q)
    blink=max((max(0,1-abs(f-b)/3) for b in (62,104,158,212)),default=0)
    hb=br*4+(s2-sq)*60                                          # kepala telat sedikit
    Hm=U@T(lookx[f],hb)@about((432,510),R(tilt[f]+(l2-lift)*0.02))
    draw(cv,headimg(blink),Hm)
    if 74<=f<131: lengan(*front[1])
    return cv
if len(sys.argv)>1:
    cv2.imwrite('sheet.jpg',np.hstack([cv2.resize(frame(int(f)),(360,640)) for f in sys.argv[1].split(',')]))
else:
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','tes-gerak-kognexia.mp4'],stdin=subprocess.PIPE)
    for f in range(N): p.stdin.write(cv2.cvtColor(frame(f),cv2.COLOR_BGR2RGB).tobytes())
    p.stdin.close(); p.wait()
