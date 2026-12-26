"""Gabungkan klip latar hijau (mis. dari Gemini) jadi video 1080x1920, 30 fps.
python3 rig/klip.py hasil.mp4 klip1.mp4 klip2.mp4 ... [--suara vo.mp3]
Ukuran dan posisi kaki robot disamakan dari frame pertama tiap klip."""
import argparse, json, subprocess, cv2, numpy as np
W,H,FPS,FADE,TINGGI,LANTAI=1080,1920,30,4,1150,1600
ap=argparse.ArgumentParser(); ap.add_argument('hasil'); ap.add_argument('klip',nargs='+'); ap.add_argument('--suara'); o=ap.parse_args()
def baca(path):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height:stream_side_data=rotation','-of','json',path]))['streams'][0]
    w,h=info['width'],info['height']
    if any(abs(d.get('rotation',0))==90 for d in info.get('side_data_list',[])): w,h=h,w
    p=subprocess.Popen(['ffmpeg','-v','error','-i',path,'-vf',f'fps={FPS}','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
    while True:
        b=p.stdout.read(w*h*3)
        if len(b)<w*h*3: break
        yield np.frombuffer(b,np.uint8).reshape(h,w,3)
def kunci(im):   # -> warna premultiplied + alpha
    f=im.astype(np.float32); b,g,r=f[...,0],f[...,1],f[...,2]; m=np.maximum(r,b)
    a=np.clip((110-(g-m))/80,0,1)
    a=cv2.erode(a,np.ones((2,2),np.uint8)); f[...,1]=np.minimum(g,m)   # kikis tepi dan buang pantulan hijau
    return np.dstack([f*a[...,None],a*255])
bg=np.zeros((H,W,3),np.float32)
for y in range(H): t=y/H; bg[y]=(92-40*t,45-25*t,48-22*t)
bg[1590:]=(62,30,38)
out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-']
    +(['-i',o.suara,'-map','0:v','-map','1:a','-c:a','aac','-shortest'] if o.suara else [])
    +['-c:v','libx264','-crf','18','-pix_fmt','yuv420p',o.hasil],stdin=subprocess.PIPE)
def tulis(fg):
    a=fg[...,3:]/255.; out.stdin.write(np.clip(fg[...,:3]+bg*(1-a),0,255).astype(np.uint8).tobytes())
ekor=[]
for n,path in enumerate(o.klip):
    M=None; antre=[]; i=0
    for im in baca(path):
        k=kunci(im)
        if M is None:
            ys,xs=np.where(k[...,3]>128)
            if not len(ys): raise SystemExit(f'{path}: robot tidak ditemukan di frame pertama')
            y0,y1=np.percentile(ys,[0.05,99.95]); cx=(np.percentile(xs,1)+np.percentile(xs,99))/2
            s=TINGGI/(y1-y0); M=np.float32([[s,0,W/2-cx*s],[0,s,LANTAI-y1*s]])
        fg=cv2.warpAffine(k,M,(W,H),flags=cv2.INTER_CUBIC); fg=np.clip(fg,0,255)
        if i<len(ekor): t=(i+1)/(len(ekor)+1); fg=ekor[i]*(1-t)+fg*t      # sambungan halus
        i+=1; antre.append(fg)
        if len(antre)>FADE: tulis(antre.pop(0))
    if M is None: raise SystemExit(f'{path}: tidak bisa dibaca')
    ekor=antre
for fg in ekor: tulis(fg)
out.stdin.close()
if out.wait(): raise SystemExit('ffmpeg gagal')
print('selesai:',o.hasil)
