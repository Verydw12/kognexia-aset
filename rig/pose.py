"""Animasi pose utuh (tanpa potong badan): jelaskan, pegang HP, kaget. 1080x1920, 30 fps.
python3 rig/pose.py [hasil.mp4]"""
import os, sys, subprocess, cv2, numpy as np
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','sumber')
W,H,FPS,TINGGI,LANTAI=1080,1920,30,1150,1600
def kunci(im):
    f=im.astype(np.float32); b,g,r=f[...,0],f[...,1],f[...,2]; m=np.maximum(r,b)
    a=cv2.erode(np.clip((110-(g-m))/80,0,1),np.ones((2,2),np.uint8)); f[...,1]=np.minimum(g,m)
    return np.dstack([f*a[...,None],a*255]).astype(np.float32)
def pasang(k):   # samakan tinggi, kaki di lantai, tengah kaki di tengah layar
    ys,xs=np.where(k[...,3]>128); y0,y1=ys.min(),ys.max()
    kx=xs[ys>y1-(y1-y0)*0.07]; cx=(kx.min()+kx.max())/2; s=TINGGI/(y1-y0)
    M=np.float32([[s,0,W/2-cx*s],[0,s,LANTAI-y1*s]])
    return np.clip(cv2.warpAffine(k,M,(W,H),flags=cv2.INTER_LANCZOS4),0,255)
def baca(n): return cv2.imread(os.path.join(D,n+'.jpg'))
def urut(n):     # pisahkan 6 robot dalam satu gambar, kiri ke kanan
    k=kunci(baca(n)); c,lab,st,_=cv2.connectedComponentsWithStats((k[...,3]>60).astype(np.uint8))
    idx=sorted(sorted(range(1,c),key=lambda i:-st[i,4])[:6],key=lambda i:st[i,0])
    return [pasang(k*(cv2.dilate((lab==i).astype(np.uint8),np.ones((5,5),np.uint8))[...,None])) for i in idx]
netral,jelas,hp,kaget=[pasang(kunci(baca(n))) for n in ('depan_a','jelaskan','pegang_hp','kaget')]
uj,uh,uk=urut('urut_jelaskan'),urut('urut_hp'),urut('urut_kaget')
# urutan: (gambar, lama dalam frame, boleh_kedip)
def tahan(im,n,kedip=True): return [(im,n,kedip)]
def antara(*ims): return [(i,3,False) for i in ims]
seq=(tahan(netral,36)+antara(uj[1],uj[2])+tahan(jelas,66)+antara(uj[2],uj[1])
    +tahan(netral,18)+antara(uh[1],uh[2],uh[3])+tahan(hp,66)+antara(uh[3],uh[2],uh[1])
    +tahan(netral,18)+antara(uk[2],uk[3])+tahan(kaget,48,False)+antara(uk[3],uk[2])+tahan(netral,30))
def kedip(img,b):   # pipihkan mata pada layar wajah
    y0,y1,x0,x1=int(H*0.20),int(H*0.62),int(W*0.22),int(W*0.78)
    roi=img[y0:y1,x0:x1].copy(); c=roi[...,:3]
    m=((c[...,0]>150)&(c[...,1]>130)&(c[...,2]<110)&(roi[...,3]>200)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m)
    mata=[i for i in range(1,n) if st[i,4]>900 and cen[i][1]<roi.shape[0]*0.55]
    mata=sorted(mata,key=lambda i:-st[i,4])[:2]
    out=img.copy(); o=out[y0:y1,x0:x1]
    for i in mata:
        e=cv2.dilate((lab==i).astype(np.uint8),np.ones((29,29),np.uint8))
        o[...,:3]=cv2.inpaint(np.clip(roi[...,:3] if i==mata[0] else o[...,:3],0,255).astype(np.uint8),e,7,cv2.INPAINT_TELEA)
    for i in mata:
        x,y,w,h=st[i,:4]; p=8; pot=roi[y-p:y+h+p,x-p:x+w+p,:3]; mm=cv2.GaussianBlur((lab[y-p:y+h+p,x-p:x+w+p]==i).astype(np.float32),(5,5),0)
        nh=max(8,int(pot.shape[0]*(1-b))); a=cv2.resize(mm,(pot.shape[1],nh))[...,None]; q=cv2.resize(pot,(pot.shape[1],nh))
        t=y-p+(pot.shape[0]-nh)//2; d=o[t:t+nh,x-p:x+w+p,:3]; d[:]=q*a+d*(1-a)
    return out
bg=np.zeros((H,W,3),np.float32)
for y in range(H): t=y/H; bg[y]=(92-40*t,45-25*t,48-22*t)
bg[1590:]=(62,30,38)
cv2.ellipse(bg,(W//2,1598),(270,30),0,0,360,(34,16,22),-1)
hasil=sys.argv[1] if len(sys.argv)>1 else 'pose-kognexia.mp4'
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',hasil],stdin=subprocess.PIPE)
f=0; ganti=-99
for im,n,boleh in seq:
    if n>3: ganti=f                       # pose utama: membal halus saat tiba
    for i in range(n):
        g=im
        if boleh and n>30 and abs(i-n//2)<3: g=kedip(im,1-abs(i-n//2)/3)
        k=f-ganti; pop=0.035*np.exp(-k/5)*np.cos(k*0.7) if 0<=k<30 and n>3 else (0.02 if n<=3 else 0)
        napas=0.006*np.sin(f/FPS*2*np.pi*0.5)
        sy=1-pop+napas; sx=1+pop*0.6-napas*0.4
        M=np.float32([[sx,0,W/2*(1-sx)],[0,sy,LANTAI*(1-sy)]])
        fg=cv2.warpAffine(g,M,(W,H),flags=cv2.INTER_LINEAR)
        a=fg[...,3:]/255.; p.stdin.write(np.clip(fg[...,:3]+bg*(1-a),0,255).astype(np.uint8).tobytes()); f+=1
p.stdin.close()
if p.wait(): raise SystemExit('ffmpeg gagal')
print('selesai',hasil,f/FPS,'detik')
