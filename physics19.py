from robust16 import *
import json
def pool(x,k):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def Y(x):return (x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,True)
def rms(x):return x.square().mean((1,2,3),keepdim=True).sqrt()
def directional(delta,r):
 # Guided diffusion for a single time step along the locally smoothest direction.
 v=Y(r)
 dirs=[(1,0),(0,1),(1,1),(1,-1)]
 def shifted(z,i,j):
  h,w=z.shape[-2:]
  return F.pad(z,(1,1,1,1),'reflect')[:,:,1+i:h+1+i,1+j:w+1+j]
 energy=[];curvature=[]
 for i,j in dirs:
  g=(shifted(v,i,j)-v).square()+(shifted(v,-i,-j)-v).square()
  energy.append(pool(g,7)/(i*i+j*j))
  curvature.append(.5*(shifted(delta,i,j)+shifted(delta,-i,-j))-delta)
 e=torch.cat(energy,1)
 weights=(-3*e/(e.mean(1,True)+1e-5)).softmax(1)
 return (torch.stack(curvature,1)*weights[:,:,None]).sum(1)
def parts(x,a,b,w,s):
 rain=x-b
 t=rms(rain)
 p=((t-.07)/.07).clamp(0,1)
 d=p*(w-a)+(1-p)*(s-a)
 scale=.006+.08*t
 global_w=1/(1+(rms(d)/scale)**4)
 local_w=1/(1+pool(d.square().mean(1,True),9)/(2*scale).square())
 v=d*global_w*local_w
 direction=directional(v,rain)
 # Separate slowly varying shifts from repeatable detail.
 lo=pool(v,15)
 high=v-lo
 # Scale by relative disagreement; protect strong edges and outliers.
 med=(pool(d.abs().mean(1,True),5)/(scale+1e-6))
 bounded=v/(1+med.square())
 # Approximate airlight opacity, with lower influence in saturated regions.
 alpha=((rain*(1-b)).sum(1,True)/((1-b).square().sum(1,True)+.02)).clamp(0,.8)
 inv=(x-alpha)/(1-alpha)-b
 chroma=(inv-Y(inv)).abs().mean(1,True)
 phys=Y(inv).clamp(-.02,.02)/(1+(chroma/.02).square())
 return b,p,v,direction,high,lo,bounded,phys
opts=[[-.4,0,.35,.75],[(.7,.7,0),(1.,1.,0),(1.4,1.4,0),(1.,.5,0),(1.4,.6,0),(1.4,1.,.5),(1.7,1.,.5),(1.1,1.1,1.)],[(0,0),(-.5,0),(.5,0),(1,0),(0,.1),(0,-.1),(.5,.1),(.5,-.1)]]
def run_stage(parts,params):
 b,p,v,dr,hi,lo,bd,phys=parts
 direction=params[0]
 out=b+.7*(v+direction*dr)
 if len(params)>1:
  h,l,m=params[1]
  out=b+h*hi+l*lo+.7*direction*dr+m*(bd-v)
 if len(params)>2:
  g,c=params[2]
  out=out+g*Y(lo)+c*phys
 return out
def choose(parts,configs):
 b,p,*_=parts
 return (1-p)*run_stage(parts,configs[0])+p*run_stage(parts,configs[1])
def cached(path):return torch.load(path,weights_only=True,map_location='cpu').cuda().float().split(3,1)
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.22)
 records=[]
 for i in range(32):
  for k in [0,1]:
   x,y,a,b,w,s,l=cached(f'valid17/{i}_{k}.pt')
   records.append((parts(x,a,b,w,s),y))
 configs=[[],[]];history=[]
 for stage,choices in enumerate(opts):
  scores=torch.zeros(2,len(choices),3,device='cuda')
  for q,y in records:
   for group in range(2):
    weight=(q[1] if group else 1-q[1]).reshape(())
    preds=torch.cat([run_stage(q,configs[group]+[o]) for o in choices])
    score=metrics(preds,y.expand_as(preds))
    scores[group,:,:2]+=weight*score
    scores[group,:,2]+=weight
  summary=scores[:,:,:2]/scores[:,:,2:]
  for g in range(2):
   configs[g].append(choices[int(summary[g,:,0].argmax())])
  print(stage,configs,summary.tolist(),flush=True)
  history.append([list(c) for c in configs])
 Path('config19.json').write_text(json.dumps(history))
 with open('results19.csv','w',newline='') as f:
  writer=csv.writer(f)
  for ds in ['Rain100L','Rain100H']:
   for i in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{i}.png').copy()).permute(2,0,1)[None].cuda()/255
    a,b=cached(f'pred11_{ds}_{i}.pt');w,s,_=cached(f'aux14_{ds}_{i}.pt')
    x=load('input');q=parts(x,a,b,w,s)
    pred=torch.cat([robust(x,a,b,w,s)[-1]]+[choose(q,c) for c in history])
    scores=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,i,*scores.flatten().tolist()]);f.flush()
if __name__=='__main__':main()
