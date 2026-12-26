import cv2, numpy as np
def key(p):
    im=cv2.imread(p); b,g,r=[im[...,i].astype(np.float32) for i in range(3)]
    ex=g-np.maximum(r,b)                      # greenness
    a=np.clip((110-ex)/80,0,1)
    g2=np.minimum(g,np.maximum(r,b)+8)        # despill
    out=np.dstack([b,g2,r,a*255]).astype(np.uint8)
    return out
