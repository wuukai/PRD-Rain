from spatial37 import *
from copy import deepcopy
def match(z,alpha):
 # Block matching on downsampled, overlapping neighbourhood descriptors.
 rgb=F.avg_pool2d(z,8);n,c,h,w=rgb.shape
 q=F.unfold(F.pad(rgb,(1,)*4,'reflect'),3).transpose(1,2)
 loc=torch.stack(torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing='ij'),-1).float().reshape(-1,2)
 far=torch.cdist(loc,loc)>2.1
 cost=-(torch.cdist(q,q).square()/0.35+4*F.avg_pool2d(alpha,8).flatten(2))
 cost.masked_fill_(~far,-1e4)
 score,index=cost.topk(5)
 weight=score.softmax(-1)
 vals=rgb.flatten(2).transpose(1,2)[torch.arange(n,device=z.device)[:,None,None],index]
 ref=(vals*weight[...,None]).sum(2).transpose(1,2).reshape(n,3,h,w)
 return F.interpolate(ref-rgb,size=z.shape[-2:],mode='bilinear',align_corners=False)
def features(x,z,a,b):
 ray=1-z
 alpha=(((x-z)*ray).sum(1,True)/(ray.square().sum(1,True)+.015)).clamp(0,.98)
 err=x-z-alpha*ray
 y=Y(z)
 mean=pool(y,7);std=(pool(y*y,7)-mean*mean).clamp_min(0).sqrt()
 gx=F.pad(.5*(y[:,:,:,2:]-y[:,:,:,:-2]),(1,1,0,0),'replicate')
 gy=F.pad(.5*(y[:,:,2:]-y[:,:,:-2]),(0,0,1,1),'replicate')
 xx,yy,xy=pool(torch.cat([gx*gx,gy*gy,gx*gy],1),7).chunk(3,1)
 norm=xx+yy+1e-5
 u=(xx-yy)/norm;v=2*xy/norm
 # Extrapolate along the background tangent using the tensor quadratic form.
 weighted=0;den=0
 pad=F.pad(y,(3,)*4,'reflect')
 def shift(i,j):return pad[:,:,3+i:3+i+y.size(2),3+j:3+j+y.size(3)]
 for i,j in [(0,3),(3,0),(2,2),(2,-2)]:
  w=torch.exp(-5*(xx*j*j+yy*i*i+2*xy*i*j)/(norm*(i*i+j*j)))
  weighted=weighted+w*(shift(i,j)+shift(-i,-j))*.5;den=den+w
 tangent=(weighted/den-y)
 return torch.cat([x,z,(x-z)*3,alpha,(a-b)*32,(z-b)*32,(y-mean)*6,std*4,u,v,match(z,alpha)*3,tangent*5],1)
def parts44(c):
 x,z=c[:,:3],c[:,3:6];alpha=c[:,9:10]
 return x,z,alpha
class Head(nn.Module):
 def __init__(self):
  super().__init__()
  self.body=nn.Sequential(nn.Conv2d(28,32,3,padding=1),Res(32),Res(32),Res(32),Res(32),nn.Conv2d(32,3,3,padding=1))
  nn.init.zeros_(self.body[-1].weight);nn.init.zeros_(self.body[-1].bias)
 def forward(self,c,z,t):
  return self.body(torch.cat([c,z,t.expand_as(z[:,:1])],1))
def hide(c,idx):
 if idx==0:c=c.clone();c[:,16:]=0
 if idx==1:c=c.clone();c[:,20:]=0
 if idx==2:c=c.clone();c[:,23:]=0
 return c
@torch.no_grad()
def sample(net,c,diff=False,steps=4):
 z=torch.zeros_like(c[:,:3])
 if not diff:return net(c,z,z[:,:1]*0+1)/32
 for i in range(steps,0,-1):
  t=i/steps;r=net(c,z,z.new_full((len(z),1,1,1),t))
  theta=t*math.pi/2;prev=(i-1)/steps*math.pi/2
  eps=(z-r*math.cos(theta))/math.sin(theta)
  z=r*math.cos(prev)+eps*math.sin(prev)
 return z/32
def read_case(i,group):
 if group=='train':
  x,y,z,a,b=torch.load(f'train44/{i}.pt',map_location='cpu',weights_only=True).cuda().float().chunk(5,1)
 else:
  x,y,a,b,w,s,_=cached(f'valid17/{i}_0.pt')
  z=candidates(x,a,b,w,s)[0].clamp(0,1)
 return features(x,z,a,b),y
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.cuda.set_per_process_memory_fraction(.26)
 torch.manual_seed(419);rng=random.Random(419)
 diff=rank==3
 net=Head().cuda();ema=deepcopy(net).requires_grad_(False).eval()
 opt=torch.optim.AdamW(net.parameters(),lr=.00025)
 steps=1200;sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00001)
 def dataset(n,grp):
  return torch.cat([torch.cat(read_case(i,grp),1).half() for i in range(n)])
 train=dataset(384,'train');val=dataset(32,'val')
 print('rank',rank,'parameters',sum(p.numel() for p in net.parameters()),flush=True)
 best=-1e6
 for i in range(steps+1):
  if i:
   u,v=rng.randrange(65),rng.randrange(65)
   data=train[torch.randint(len(train),(8,),device='cuda'),:,u:u+64,v:v+64].float()
   c=hide(data[:,:24],rank);target=data[:,24:]
   x,z,alpha=parts44(c);truth=32*(target-z)
   t=torch.rand(len(x),1,1,1,device='cuda');t[::2]=1
   noise=torch.randn_like(z)
   noisy=truth*(t*math.pi/2).cos()+noise*(t*math.pi/2).sin()
   noisy[::4]=0
   pred=net(c,noisy if diff else noise*0,t if diff else t*0+1)
   weight=(.2+alpha*3).clamp(.2,1.5) if diff else (.25+4*alpha*(1-alpha))
   scale=truth.square().mean((1,2,3),True)+.05
   loss=(((pred-truth).square()*weight)/scale).mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();sch.step()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.03,1/(i+1)))
  if i%200==0 or i==50:
   with torch.no_grad():
    stats=[]
    for batch in val.split(4):
     c=hide(batch[:,:24].float(),rank);y=batch[:,24:].float()
     out=c[:,3:6]+sample(ema,c,diff)
     stats.append(metrics(out,y))
    score=torch.cat(stats).mean(0)
    print(rank,i,score.tolist(),flush=True)
    if score[0].item()>best:
     torch.save(ema.state_dict(),f'head44_{rank}.pt');best=score[0].item()
    if i==steps:torch.save(ema.state_dict(),f'last44_{rank}.pt')
if __name__=='__main__':main()
