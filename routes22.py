from physics19 import *
def routes(x,a,b,w,s):
 q=parts(x,a,b,w,s)
 b,p,v,dr,hi,lo,bd,phys=q
 prior=run_stage(q,[-.4,(1.4,1.4,0),(.5,.1)])
 initial=b+.7*v
 # Bounded luminance correction with complementary opacity and chroma controls
 rain=x-b
 gain=(1-(Y(rain).abs()/.25).clamp(0,1))
 clean=(1-(pool(Y(v).abs(),5)/.02).clamp(0,1))
 extra=phys*gain*clean
 light=[prior,prior+.15*extra,prior+.3*extra,prior+.5*extra,prior+.7*extra]
 # Geometric extrapolation only in consistent, small-disagreement regions
 safety=1/(1+(rms(w-a)/(.004+.06*rms(rain)))**6)
 fine=v-pool(v,7)
 heavy=[initial,initial+.30*v*safety,initial+.55*v*safety,initial+.35*fine*safety,initial+.6*fine*safety,initial+.4*(fine-.5*dr)*safety]
 return p,light,heavy
def output(x,a,b,w,s,idx):
 p,light,heavy=routes(x,a,b,w,s)
 return light[idx[0]]*(1-p)+heavy[idx[1]]*p
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.2)
 agg=[torch.zeros(n,3,device='cuda') for n in [5,6]]
 for i in range(32):
  for k in range(2):
   x,y,a,b,w,s,_=cached(f'valid17/{i}_{k}.pt')
   p,light,heavy=routes(x,a,b,w,s)
   for t,group in enumerate([light,heavy]):
    weight=(p if t else 1-p).reshape(())
    preds=torch.cat(group)
    agg[t][:,:2]+=weight*metrics(preds,y.expand_as(preds))
    agg[t][:,2]+=weight
 scores=[m[:,:2]/m[:,2:] for m in agg]
 idx=[int(m[:,0].argmax()) for m in scores]
 print(idx,[m.tolist() for m in scores],flush=True)
 Path('config22.json').write_text(json.dumps(idx))
 with open('results22.csv','w',newline='') as file:
  writer=csv.writer(file)
  for ds in ['Rain100L','Rain100H']:
   for i in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{i}.png').copy()).permute(2,0,1)[None].cuda()/255
    a,b=cached(f'pred11_{ds}_{i}.pt');w,s,_=cached(f'aux14_{ds}_{i}.pt')
    x=load('input');p,l,h=routes(x,a,b,w,s)
    variants=[(0,0),(idx[0],0),idx,(2,2),(3,4),(1,5)]
    pred=torch.cat([(1-p)*l[g]+p*h[k] for g,k in variants])
    vals=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,i,float(p),*vals.flatten().tolist()]);file.flush()
if __name__=='__main__':main()
