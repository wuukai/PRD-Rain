from routes22 import *
def setup(x,a,b,w,s):
 q=parts(x,a,b,w,s)
 _,p,v,*_=q
 initial=output(x,a,b,w,s,[4,0])
 factor=(1-(Y(x-b).abs()/.25).clamp(0,1))*(1-(pool(Y(v).abs(),5)/.02).clamp(0,1))
 def projection(air,ridge):
  ray=air-b
  alpha=(((x-b)*ray).sum(1,True)/(ray.square().sum(1,True)+ridge)).clamp(0,.8)
  err=(x-alpha*air)/(1-alpha)-b
  color=(err-Y(err)).abs().mean(1,True)
  return Y(err).clamp(-.02,.02)/(1+(color/.02).square())
 bright=pool(Y(b),11)
 base=projection(1,.02)
 air=[1.,1.,1.1,1.25,1.6,2.,4.,.9,1.+.5*bright,1.+bright,1.+(1-bright)*.5]
 light=[initial+(1-p)*(.1+.7*factor)*(projection(value,.02 if i!=1 else .002)-base) for i,value in enumerate(air)]
 return x,light,p
def bound(x,z,t):
 return z-torch.relu(z-x-t/255)
def clamp_candidates(x,z,p):
 return [z]+[z+(bound(x,z,t)-z)*w for w in [1.,1-p] for t in [0.,1.,2.,4.]]
def support_candidates(x,z,p):
 # Weak estimated attenuation: combine the original measurement with the restored estimate
 r=(x-z)
 dist=r.square().mean(1,True)
 sigmas=[1.,2.,3.,5.,8.,12.]
 return [z]+[z+(1-p)*r*torch.exp(-dist/(2*(t/255)**2)) for t in sigmas]
def stage(q,i,idx):
 x,light,p=q
 if i==0:return light
 first=light[idx[0]]
 options=clamp_candidates(x,first,p)
 if i==1:return options
 return support_candidates(x,options[idx[1]],p)
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.25)
 records=[]
 for i in range(32):
  for k in [0,1]:
   x,y,a,b,w,s,_=cached(f'valid17/{i}_{k}.pt')
   records.append((setup(x,a,b,w,s),y))
 idx=[]
 for i in range(3):
  total=0
  for q,y in records:
   pred=torch.cat(stage(q,i,idx))
   total=total+metrics(pred,y.expand_as(pred))
  total/=len(records)
  idx.append(int(total[:,0].argmax()))
  print(idx,total.tolist(),flush=True)
 Path('config31.json').write_text(json.dumps(idx))
 with open('results31.csv','w',newline='') as file:
  writer=csv.writer(file)
  for ds in ['Rain100L','Rain100H']:
   for i in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{i}.png').copy()).permute(2,0,1)[None].cuda()/255
    a,b=cached(f'pred11_{ds}_{i}.pt');w,s,_=cached(f'aux14_{ds}_{i}.pt')
    q=setup(load('input'),a,b,w,s)
    pred=torch.cat([q[1][0]]+[stage(q,k,idx)[idx[k]] for k in range(3)]+[q[1][v] for v in (1,3,6,9)]+[bound(q[0],q[1][0],0)])
    scores=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,i,*scores.flatten().tolist()]);file.flush()
if __name__=='__main__':main()
