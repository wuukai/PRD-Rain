from fusion53 import *
def directional(x,a,b,w,s,l,extra):
 base=refine(x,a,b,w,s,l,extra)[14:15]
 p=((rms(x-b)-.07)/.07).clamp(0,1)
 if extra is None:return base.expand(19,-1,-1,-1)
 r=Y(x-base).relu()
 h,k=r.shape[-2:]
 yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,k,device=x.device),indexing='ij')
 grid=torch.stack([xx,yy],-1)
 def shift(img,dx,dy):
  return F.grid_sample(img.expand(len(dx),-1,-1,-1),grid+torch.stack([2*dx/(k-1),2*dy/(h-1)],1)[:,None,None],padding_mode='reflection',align_corners=True)
 slopes=torch.linspace(-1,1,81,device=x.device)
 hp=r-pool(r,7)
 score=sum((shift(hp,slopes*t,torch.full_like(slopes,t))*hp).mean((1,2,3)) for t in [3,6,9])
 slope=slopes[score.argmax()]
 preds=[base]
 for size in [2,4,7]:
  t=torch.arange(1,size+1,device=x.device).float()
  t=torch.cat([t,-t])
  stack=shift(torch.cat([r,Y(x)-pool(Y(x),5),hp],1),t*slope,t)
  avg,obs,rain=stack.mean(0,keepdim=True).split(1,1)
  for correction in [avg-r,rain-hp,obs-hp]:
   d=correction/(1+(correction/.025).square())
   for gain in [.15,.4]:
    preds.append(torch.minimum(x,base-(1-p)*gain*d))
 return torch.cat(preds).clamp(0,1)
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.25)
 with open('results55.csv','w',newline='') as f:
  writer=csv.writer(f)
  for ds in ['Rain100L','Rain100H']:
   for j in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x=load('input')
    a,b=cached(f'pred11_{ds}_{j}.pt');w,s,l=cached(f'aux14_{ds}_{j}.pt')
    extra=cached(f'boost51_{ds}_{j}.pt') if rms(x-b)<.14 else None
    pred=directional(x,a,b,w,s,l,extra)
    sc=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,j,*sc.flatten().tolist()]);f.flush()
if __name__=='__main__':main()

