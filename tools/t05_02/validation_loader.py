"""Train/validation only, matching historical loader sampling semantics."""
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from . import common as c


def loaders(cfg, split_hashes, *, dataset_cls=None, pin_memory=None):
    if dataset_cls is None:
        from data.moment_loader import MomentJetDataset
        dataset_cls = MomentJetDataset
    c.require(cfg['fold'] is None and cfg['moments']==[1,2,3], 'Unexpected dataset configuration')
    root=Path(cfg['dataset_root'])
    datasets=[]
    for split,n in [('train',11200),('val',1400)]:
        path=c.inside(root/'splits',split+'.csv')
        c.require(c.sha(path)==split_hashes[split], 'Split checksum mismatch')
        ds=dataset_cls(path,root,cfg['moments'],True,True)
        c.require(len(ds)==n,'Split count mismatch')
        datasets.append(ds)
    c.require(not ({str(p) for p in datasets[0].paths}&{str(p) for p in datasets[1].paths}),'Aggregate overlap')
    if pin_memory is None: pin_memory=torch.cuda.is_available()
    generator=torch.Generator().manual_seed(cfg['seed'])
    return tuple(DataLoader(ds,batch_size=cfg['batch_size'],shuffle=i==0,num_workers=0,pin_memory=pin_memory,persistent_workers=False,generator=generator if i==0 else None) for i,ds in enumerate(datasets))
