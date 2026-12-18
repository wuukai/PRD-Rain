from support34 import *
def combine(x,a,b,w,s,l,extra):
 _,lights,p=setup(x,a,b,w,s)
 z=lights[1]
 def fix(t):
  r=x-t
  return torch.minimum(x,t+(1-p)*r*torch.exp(-r.square().mean(1,True)/(2*(1.5/255)**2)))
 ref=fix(z)
 e=l-a
 heavy=torch.minimum(x,ref+.25*p*e/(1+pool(e.square().mean(1,True),9)/.0004))
 if extra is None:extra=[a]*3
 u,v,g=extra
 out=[ref,heavy]
 for q in (u,v,g,(u+v+g)/3):
  d=q-a
  agree=1/(1+pool(d.square().mean(1,True),7)/.0004)
  for c in [.4,.8]:
   out.append(heavy+fix(z+(1-p)*c*agree*d)-ref)
 # Sparse achromatic rain: restrict the residual to a nonnegative single intensity
 # if no color channel is saturated; shrink weak support more on textured backgrounds.
 for q in [a,u,(u+v+g)/3]:
  d=q-a
  t=z+(1-p)*.5*d/(1+pool(d.square().mean(1,True),7)/.0004)
  r=Y(x-t).relu()
  clean=(x.amax(1,True)<.995).float()
  std=(pool(Y(t).square(),5)-pool(Y(t),5).square()).clamp_min(0).sqrt()
  for k in [0.,.04,.09,.16]:
   tau=(1.5/255+k*std).clamp_max(.05)
   rain=r*(1-torch.exp(-.5*(r/tau).square()))
   out.append(heavy+(1-p)*clean*(x-rain-ref))
 return torch.cat(out).clamp(0,1)
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.25)
 with open('results51.csv','w',newline='') as f:
  writer=csv.writer(f)
  for ds in ['Rain100L','Rain100H']:
   for j in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x=load('input')
    a,b=cached(f'pred11_{ds}_{j}.pt');w,s,l=cached(f'aux14_{ds}_{j}.pt')
    extra=cached(f'boost51_{ds}_{j}.pt') if rms(x-b)<.14 else None
    pred=combine(x,a,b,w,s,l,extra)
    sc=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,j,*sc.flatten().tolist()]);f.flush()
if __name__=='__main__':main()
