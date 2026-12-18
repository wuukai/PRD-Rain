import numpy as np,csv
from pathlib import Path
def read56(name):
 with open(Path(__file__).parent/'v56'/(name+'56.csv')) as f:
  rows=list(csv.reader(f))
 d={(ds,int(j)):v for ds,j,*v in rows}
 assert len(rows)==len(d)==200
 x=np.array([[d[ds,i] for i in range(1,101)] for ds in ('Rain100L','Rain100H')],float)
 assert np.isfinite(x).all()
 return x
scores=read56('results').reshape(2,100,25,2)
changed=read56('changed')
means=scores.mean(1)
delta=scores[:,:,:,0]-scores[:,:,:1,0]
with open(Path(__file__).parent/'v56/summary.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['config','L_PSNR','L_SSIM','H_PSNR','H_SSIM','L_changed','H_changed','L_wins','H_wins'])
 for i in range(25):
  vals=[*means[:,i].flatten(),*changed[:,:,i].mean(1),*(delta[:,:,i]>0).sum(1)]
  w.writerow([i,*vals])
  print(i,*np.round(vals,6))
