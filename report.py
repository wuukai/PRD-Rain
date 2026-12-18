from pathlib import Path
import csv, numpy as np
def table(pattern,config):
 records={}
 for path in Path('.').glob(pattern):
  for ds,j,*v in csv.reader(path.open()):
   key=ds,int(j)
   assert key not in records
   records[key]=np.array(v,float).reshape(-1,2)[config]
 assert len(records)==200
 return np.array([[records[d,j] for j in range(1,101)] for d in ['Rain100L','Rain100H']])
for name,path,c in [('Input','examples/input.csv',0),('Views','v11/eval11_*.csv',1),('Spectral','results55.csv',0),('Directional','results55.csv',2),('Diffusion','v56/results56.csv',2)]:
 val=table(path,c)
 print(name,val.mean(1).round(7))
ref=table('v56/results56.csv',0)
assert np.allclose(ref,table('results55.csv',2),atol=1e-4)
for delta in (val-ref)[:,:,0]:
 print('gain, wins, bootstrap 95%',delta.mean(),(delta>0).sum(),np.percentile(np.random.default_rng(56).choice(delta,(10000,100)).mean(1),[2.5,97.5]))
for gain,c in [(0,0),(.125,1),(.25,2),(.5,3),(1,4)]:
 s=table('v56/results56.csv',c)
 print(gain,s.mean(1)[:,0],(s>ref).sum(1)[:,0])
