import sys; sys.path.insert(0,'/home/user/exp')
import numpy as np, torch, torch.nn.functional as F_
from v4 import make_windows, build_grid
s=dict(np.load('/home/user/vsc/DATA/static.npz')); t=np.load('/home/user/vsc/DATA/train.npz')
FULL = len(sys.argv)>1 and sys.argv[1]=='full'
g=build_grid(s)
def aligned(X, dx=0, dy=0):
    x=torch.flip(torch.from_numpy(X),dims=[2]); B,nf=x.shape[0],x.shape[1]
    xc=x.permute(0,1,4,2,3).reshape(B,nf*4,17,13)
    gg=g.clone(); gg[...,0]+=dx*2/12; gg[...,1]+=dy*2/16
    return F_.grid_sample(xc,gg.expand(B,-1,-1,-1),mode='bilinear',align_corners=True,padding_mode='border').numpy()
def prep(Xraw,tt):
    X=make_windows(Xraw.astype(np.float32),3,2); n=len(X); P=70*35
    parts=[]
    for dx,dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
        A=np.concatenate([aligned(X[i:i+128],dx,dy) for i in range(0,n,128)])
        parts.append(A.reshape(n,20,P) if (dx,dy)==(0,0) else A.reshape(n,20,P)[:,8:12])  # vecinos: solo t
    h=np.array([int(x[-2:]) for x in tt]); ang=2*np.pi*h/24
    Xm=X.mean(axis=(2,3)).reshape(n,-1)
    parts.append(np.repeat(np.stack([np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang)],1)[:,:,None],P,2))
    parts.append(np.repeat(Xm[:,:,None],P,2))
    return np.concatenate(parts,1).astype(np.float32)
tt=t['times'].astype(str); Fa=prep(t['X'],tt); Y=t['Y'].astype(np.float32).reshape(len(Fa),-1,4)
C=np.array([25.360,2.0652,2.6776,2.0876])
def fit_pred(F,Yt,w,T,lam):
    mu=F.mean(0,keepdims=True); sd=F.std(0,keepdims=True)+1e-6
    Fn=np.concatenate([(F-mu)/sd,np.ones((len(F),1,F.shape[2]),np.float32)],1); Tn=np.concatenate([(T-mu)/sd,np.ones((len(T),1,F.shape[2]),np.float32)],1)
    nf=Fn.shape[1]; out=np.zeros((len(T),F.shape[2],4),np.float32); COEF=np.zeros((F.shape[2],nf,4),np.float32)
    for p0 in range(0,F.shape[2],128):
        A=Fn[:,:,p0:p0+128].transpose(2,0,1); W=A*w[None,:,None]
        E=np.eye(nf); E[-1,-1]=0
        G=np.einsum('pnf,png->pfg',W,A)+lam*E[None]
        B=np.einsum('pnf,npc->pfc',W,Yt[:,p0:p0+128])
        coef=np.linalg.solve(G,B); COEF[p0:p0+128]=coef
        out[:,p0:p0+128]=np.einsum('pnf,pfc->npc',Tn[:,:,p0:p0+128].transpose(2,0,1),coef)
    np.savez('mos3_coef.npz', mu=mu, sd=sd, coef=COEF)
    return out
if not FULL:
    va=np.array([x>='2024061500' for x in tt]); tr=~va
    w=np.exp(1.5*np.linspace(-1,0,tr.sum())).astype(np.float32)
    for lam in [3.0,20.0]:
        P=fit_pred(Fa[tr],Y[tr],w,Fa[va],lam); r=np.sqrt(((P-Y[va])**2).mean((0,1))); print('lam',lam,1-(r/C).mean(),np.round(r/C,3),flush=True)
        np.save(f'pred_MOS3_{lam}.npy',P.reshape(-1,70,35,4))
else:
    lam=float(sys.argv[2]); te=np.load('/home/user/vsc/DATA/test.npz'); Ft=prep(te['X'],te['times'].astype(str))
    w=np.exp(1.5*np.linspace(-1,0,len(Fa))).astype(np.float32)
    P=fit_pred(Fa,Y,w,Ft,lam).reshape(-1,70,35,4); P[...,0]=np.clip(P[...,0],0,100); np.save('mos3_test.npy',P); print(P.shape)
