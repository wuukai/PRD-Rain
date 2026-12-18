from optics31 import *
def restore(x,a,b,w,s):
 _,lights,p=setup(x,a,b,w,s)
 z=lights[1];r=x-z
 dist=r.square().mean(1,True)
 def keep(sig):
  return torch.minimum(x,z+(1-p)*r*torch.exp(-dist/(2*(sig/255)**2)))
 m=keep(1.)
 n=keep(1.5)
 # Gaussian posterior with an atom for pixels free of streaks
 noise=pool(dist,5).sqrt()
 def post(sig,odds):
  confidence=1/(1+odds*(1+noise*25)*torch.exp((dist/(2*(sig/255)**2)).clamp_max(30)))
  return torch.minimum(x,z+(1-p)*r*confidence)
 candidates=[m,n,post(1.5,.08),keep(1.25),keep(2),keep(2.5),keep(3),post(1,.05),post(1.25,.1),post(2,.1)]
 return candidates
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.2)
 with open('results34.csv','w',newline='') as file:
  writer=csv.writer(file)
  for ds in ['Rain100L','Rain100H']:
   for i in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{i}.png').copy()).permute(2,0,1)[None].cuda()/255
    a,b=cached(f'pred11_{ds}_{i}.pt');w,s,_=cached(f'aux14_{ds}_{i}.pt')
    x=load('input')
    pred=torch.cat([output(x,a,b,w,s,[4,0])]+restore(x,a,b,w,s))
    scores=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,i,*scores.flatten().tolist()]);file.flush()
if __name__=='__main__':main()
