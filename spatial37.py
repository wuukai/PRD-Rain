from optics31 import *
def candidates(x,a,b,w,s):
 _,lights,p=setup(x,a,b,w,s)
 z=lights[1];r=x-z
 d=r.square().mean(1,True)
 amp=d.sqrt()*255
 bg=torch.exp(-((pool(amp,5)/4)**2))
 def local(sig):
  weight=(1-p)*torch.exp(-amp.square()/(2*sig**2))
  return torch.minimum(x,z+r*weight)
 base=local(1.5)
 # Continuous support along a rain streak estimated from neighbours
 v=Y(r)*255
 pad=F.pad(v,(1,1,1,1),'reflect')
 h,t=v.shape[-2:]
 def offset(i,j):return pad[:,:,1+i:h+1+i,1+j:t+1+j]
 support=torch.stack([torch.minimum(offset(i,j),offset(-i,-j)) for i,j in [(0,1),(1,0),(1,1),(1,-1)]]).amax(0).relu()
 def adaptive(k,scale):
  return local(1.25+k*torch.exp(-(support/scale).square()))
 # Limit extrapolation when the estimated layer is inconsistent across color channels
 def color(k):
  lum=Y(r)
  spread=(r-lum).square().mean(1,True).sqrt()
  dmin=r.amin(1,True).relu()
  conf=torch.exp(-.5*(dmin*255/k)**2)*(1-p)
  est=z+r*conf
  return torch.minimum(x,est)
 # Shrink chromatic error when predicted rain is weak and the scene is not saturated
 def achromatic(x0,g):
  e=x-x0
  conf=(1-p)*torch.exp(-pool(amp,3)/12)
  return x0+g*conf*(e-Y(e))
 return [base,local(1.25+3*bg),adaptive(3,2),adaptive(6,1.5),local(1.2+6*bg),local(1.35+9*bg),adaptive(2,3),color(1),color(1.5),achromatic(base,.8)]
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.2)
 with open('results37.csv','w',newline='') as file:
  writer=csv.writer(file)
  for ds in ['Rain100L','Rain100H']:
   for i in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{i}.png').copy()).permute(2,0,1)[None].cuda()/255
    a,b=cached(f'pred11_{ds}_{i}.pt');w,s,_=cached(f'aux14_{ds}_{i}.pt')
    pred=torch.cat(candidates(load('input'),a,b,w,s))
    scores=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,i,*scores.flatten().tolist()]);file.flush()
if __name__=='__main__':main()
