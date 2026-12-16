"""Offline validation-only reporting from the accepted T05-02 export."""
import argparse, csv, hashlib, json, tarfile, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from tools.t05_01.metrics import joint
from tools.t05_02.evaluation_v1 import matrix, regression

ARCHIVE='379c761f6a5c7c433ad11dcee027092a5d66f94a717ef16a79c3efae12735598'
PINS={'training_freeze.json':'1d3146064dbcb6bbdb3b5f5ff46d5fb61d7feb3e58541ff716136aa827472aca','evaluation_manifest.json':'aa1348bece043350af4d1f96d520e97cb509e88f76e6956c8a44bad46226d46f','inference_audit.json':'c2d62df51453ce827a5e948c1e1beeb112891dd34ac34e1bd3dacad95855ba04'}
def check(x,msg):
    if not x: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,d): Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def extract(archive,root):
    check(sha(archive)==ARCHIVE,'Archive fingerprint')
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            p=Path(m.name);check(not p.is_absolute() and '..' not in p.parts and (m.isfile() or m.isdir()),'Unsafe member')
        t.extractall(root)
    lines=(root/'SHA256SUMS').read_text().splitlines(); listed={}
    for line in lines:
        h,p=line.split('  ',1);p=Path(p);check(not p.is_absolute() and '..' not in p.parts and p not in listed,'Unsafe checksum path');listed[p]=h
    check(len(lines)==len(listed)==801 and set(listed)=={p.relative_to(root) for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS'},'Export coverage')
    for p,h in listed.items():check(sha(root/p)==h,'Export checksum '+str(p))

def report(root,out):
    prov=root/'provenance'; f,m,a=[load(prov/k) for k in PINS]
    for k,v in PINS.items():check(sha(prov/k)==v,'Provenance '+k)
    check(sha(prov/'metric_definitions.json')==f['metric_definitions_sha256'],'Definitions')
    check(sha(Path(__file__).parents[1]/'t05_01/metrics.py')==f['metric_source_sha256'],'Metric implementation')
    refs,cps=matrix(f);check(refs==m['references'] and cps==m['checkpoints'],'Frozen selection')
    check(a['status']=='PASS' and a['verified']==list(range(31)) and not a['missing'] and not a['pending'] and not a['test_evaluated'] and m['split']=='val','Audit scope')
    check(a['manifest_sha256']==PINS['evaluation_manifest.json'] and a['freeze_sha256']==PINS['training_freeze.json'] and a['validation_data_sha256']==m['validation_data_sha256'],'Audit binding')
    metrics={}; classes=[]; samples=[]; conf={}; aligned=None; maxdiff=0.; baselines=pd.read_csv(prov/'t05_01_per_seed_metrics.csv')
    for i,r in enumerate(cps):
        h=r['checkpoint_sha256']; p=root/'predictions'/h; rec=load(p/'receipt.json'); ar=a['receipts'][i]
        check(ar['index']==i and ar['checkpoint_sha256']==h and sha(p/'receipt.json')==ar['receipt_sha256'] and sha(p/'predictions.npz')==ar['predictions_sha256']==rec['predictions_sha256'],'Cache binding')
        check(rec['checkpoint_sha256']==h and rec['manifest_sha256']==PINS['evaluation_manifest.json'] and rec['status']=='PASS' and rec['split']=='val' and not rec['test_evaluated'] and not rec['training_performed'],'Receipt scope')
        with np.load(p/'predictions.npz',allow_pickle=False) as z:
            ids,ya,yq,x,y=[z[k] for k in ['sample_ids','true_alpha','true_q0','alpha_logits','q0_logits']]
        check(len(ids)==len(set(ids))==1400 and np.array_equal(np.bincount(ya*5+yq,minlength=35),[40]*35),'Validation coverage')
        if aligned is None:aligned=(ids,ya,yq)
        check(all(np.array_equal(v,w) for v,w in zip(aligned,(ids,ya,yq))),'Sample alignment')
        met,cls,cm,pa,pq=joint(ya,yq,x,y);check(set(met)==set(rec['metrics']),'Metric schema');d=max(abs(v-rec['metrics'][k]) for k,v in met.items());check(d<=1e-10,'Metric mismatch');maxdiff=max(maxdiff,d)
        regression(met,r,f)
        if r['arm']=='historical' and r['kind']=='cumulative_best':
            old=baselines[(baselines.system=='CLIP joint')&(baselines.seed==r['seed'])].iloc[0]
            for k in set(met)&set(old.index):check(abs(met[k]-old[k])<=(1e-5 if k in ('alpha_ce','q0_ce','joint_nll') else 1e-10),'Historical regression')
        metrics[h]=met;conf[h]=cm
        for task,rows in cls.items():classes.extend(dict(checkpoint_sha256=h,task=task,**v) for v in rows)
        samples.extend(dict(checkpoint_sha256=h,sample_id=str(s),true_alpha=int(aa),true_q0=int(qq),pred_alpha=int(ap),pred_q0=int(qp)) for s,aa,qq,ap,qp in zip(ids,ya,yq,pa,pq))
    histories=[]; telemetry=[]; histories_by={}
    for run in f['production_runs']:
        arm,seed=run['arm'],run['seed']; name=f'{arm}_seed_{seed}'; p=root/'histories'/f'{name}.csv';check(sha(p)==run['history_sha256'],'History hash')
        with p.open() as stream: rows=list(csv.DictReader(stream))
        check([int(r['epoch']) for r in rows]==list(range(1,201)),'History coverage'); histories_by[arm,seed]=rows
        histories.extend(dict(arm=arm,seed=seed,**r) for r in rows); prev=None
        for e in range(80,201):
            p=root/'journals'/name/f'epoch_{e:06d}.json';r=load(p);check(r['previous_sha256']==prev and r['epoch']==e and r['row']==rows[e-1] and r['manifest_sha256']==run['manifest_sha256'],'Journal chain/history');prev=sha(p)
            if str(e) in run['milestones']:check(r==run['milestones'][str(e)],'Milestone')
            if e>80:
                t=r['telemetry'];s=t['stage3c'];check(s['code']==f['training_identity'] and s['authorization_sha256']==f['authorization_sha256'] and s['scope']=='production' and s['optimizer_steps']==1400 and t['optimizer_steps_skipped']==0,'Telemetry')
                telemetry.append(dict(arm=arm,seed=seed,epoch=e,job_id=s['runtime']['job_id'],elapsed_seconds=t['elapsed_seconds'],samples_per_second=t['samples_per_second'],peak_allocated_bytes=t['cuda_peak_allocated_bytes'],peak_reserved_bytes=t['cuda_peak_reserved_bytes'],optimizer_steps=t['optimizer_steps_completed'],**{'lr_'+k:v for k,v in t['learning_rates'].items()}))
        check(prev==run['journal_tip_sha256'],'Journal tip')
    df=pd.DataFrame([dict(**{k:r[k] for k in ('arm','seed','budget','kind','epoch','checkpoint_sha256')},**metrics[r['checkpoint_sha256']]) for r in refs]); keys=['arm','budget','kind']; fields=list(next(iter(metrics.values())))
    summary=df.groupby(keys)[fields].agg(['mean','std']);summary.columns=['_'.join(x) for x in summary.columns];summary=summary.reset_index();check(len(summary)==20,'Summary coverage')
    paired=[]
    for _,r in df[df.arm!='historical'].iterrows():
        base=df[(df.arm=='historical')&(df.seed==r.seed)&(df.kind==('terminal' if r.kind=='terminal' else 'cumulative_best'))].iloc[0]
        paired.append(dict(arm=r.arm,budget=r.budget,kind=r.kind,seed=r.seed,reference='historical',**{k:r[k]-base[k] for k in fields}))
        if r.arm=='restart25':
            base=df[(df.arm=='exact')&(df.seed==r.seed)&(df.budget==r.budget)&(df.kind==r.kind)].iloc[0];paired.append(dict(arm=r.arm,budget=r.budget,kind=r.kind,seed=r.seed,reference='exact',**{k:r[k]-base[k] for k in fields}))
    hdf=pd.DataFrame(histories);tdf=pd.DataFrame(telemetry); pdf=pd.DataFrame(paired)
    ps=pdf.groupby(keys+['reference'])[fields].agg(['mean','std']);ps.columns=['_'.join(x) for x in ps.columns];ps=ps.reset_index()
    for name,data in [('per_reference_metrics',df),('summary_mean_sd',summary),('paired_seed_differences',pdf),('paired_summary',ps),('per_class_metrics',pd.DataFrame(classes)),('per_sample_predictions',pd.DataFrame(samples)),('epoch_history',hdf),('epoch_telemetry',tdf)]:data.to_csv(out/(name+'.csv'),index=False)
    cost=tdf.assign(segment=((tdf.epoch-81)//40+1)*40+80).groupby(['arm','seed','segment']).agg(epoch_seconds=('elapsed_seconds','sum'),mean_samples_per_second=('samples_per_second','mean'),peak_reserved_bytes=('peak_reserved_bytes','max'),optimizer_steps=('optimizer_steps','sum')).reset_index();cost.to_csv(out/'compute_cost.csv',index=False)
    np.savez_compressed(out/'confusion_matrices.npz',**{h+'_'+k:v for h,cm in conf.items() for k,v in cm.items()})
    figures(out,df,summary,hdf,tdf,conf,fields)
    shutil.copytree(prov,out/'provenance')
    save(out/'report_audit.json',dict(status='PASS',archive_sha256=ARCHIVE,provenance=PINS,references=60,checkpoints=31,validation_samples=1400,sample_inferences=43400,journal_records=726,history_rows=1200,metric_values_checked=31*len(fields),max_metric_difference=maxdiff,training_performed=False,test_evaluated=False,scope='offline exported artifacts; HPC checkpoint and dataset bytes not re-read'))
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in sorted(out.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
    print(summary[['arm','budget','kind','joint_accuracy_mean','joint_macro_f1_mean','joint_top5_mean','joint_within1_mean','joint_nll_mean']].to_string(index=False));print('PASS',31*len(fields),'metric comparisons')

def figures(out,df,s,h,t,conf,fields):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    dest=out/'figures';dest.mkdir()
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    def finish(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');fig.savefig(dest/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
    arms=['exact','restart25']; labels={'exact':'Exact','restart25':'Restart25','historical':'Historical'}
    for num,keys,ylabel in [('01',['train_joint_accuracy','val_joint_accuracy'],'Joint accuracy (%)'),('02',['train_loss','val_loss'],'Objective loss'),('04',['gap'],'Objective gap (validation − training)')]:
        fig,ax=plt.subplots(figsize=(5.4,3.1)); d=h.copy();d['gap']=d.val_loss.astype(float)-d.train_loss.astype(float);d['epoch']=d.epoch.astype(int)
        for arm in arms:
            for j,k in enumerate(keys):
                g=d[d.arm==arm].groupby('epoch')[k].apply(lambda x:x.astype(float).mean());ax.plot(g.index,g.values*(100 if num=='01' else 1),label=labels[arm]+(' / '+('train' if j==0 else 'val') if len(keys)>1 else ''),linestyle='-' if j==0 else '--')
        ax.axvline(80,color='0.5',ls=':');ax.set(xlabel='Cumulative epoch',ylabel=ylabel);ax.legend(fontsize=8);finish(fig,'F'+num)
    fig,ax=plt.subplots(figsize=(5.4,3.1));
    for arm in arms:
        for seed in (42,123,2026):
            d=t[(t.arm==arm)&(t.seed==seed)];ax.plot(d.epoch,d.lr_backbone,label=f'{labels[arm]} {seed}',ls='-' if arm=='exact' else '--')
    ax.set(xlabel='Cumulative epoch',ylabel='Recorded backbone learning rate',yscale='log');ax.legend(fontsize=7,ncol=2);finish(fig,'F03')
    def groups(kind='cumulative_best',budget=200):return s[(s.kind==kind)&((s.budget==budget)|(s.arm=='historical'))].set_index('arm').loc[['historical','exact','restart25']]
    fig,ax=plt.subplots(figsize=(5.4,3.1))
    for arm in arms:
        d=pd.concat([s[(s.arm=='historical')&(s.kind=='cumulative_best')],s[(s.arm==arm)&(s.kind=='cumulative_best')]]).sort_values('budget')
        for k,ls in [('joint_accuracy','-'),('joint_macro_f1','--')]:ax.errorbar(d.budget,d[k+'_mean']*100,yerr=d[k+'_std']*100,marker='o',ls=ls,label=labels[arm]+' '+('accuracy' if ls=='-' else 'F1'),capsize=2)
    ax.set(xlabel='Training budget (epochs)',ylabel='Validation metric (%)',xticks=[80,120,160,200]);ax.legend(fontsize=7);finish(fig,'F05')
    for num,ks,yl in [('06',['joint_top1','joint_top3','joint_top5','joint_within1','joint_within2'],'Validation accuracy (%)'),('07',['alpha_mae_physical','alpha_rmse_physical','q0_mae_physical','q0_rmse_physical'],'Physical error (parameter units)')]:
        fig,ax=plt.subplots(figsize=(6.2,3.2));d=groups();xx=np.arange(len(ks));scale=100 if num=='06' else 1
        for i,arm in enumerate(d.index):ax.bar(xx+(i-1)*.25,[d.loc[arm,k+'_mean']*scale for k in ks],width=.25,yerr=[d.loc[arm,k+'_std']*scale for k in ks],label=labels[arm],capsize=2)
        ax.set_xticks(xx,[k.replace('joint_','').replace('_physical','').replace('_',' ') for k in ks]);ax.set_ylabel(yl);ax.legend(fontsize=8);finish(fig,'F'+num)
    fig,ax=plt.subplots(figsize=(5.4,3.1));base=df[(df.arm=='historical')&(df.kind=='cumulative_best')].set_index('seed');
    for i,arm in enumerate(arms):
        d=df[(df.arm==arm)&(df.budget==200)&(df.kind=='cumulative_best')].set_index('seed');ax.bar(np.arange(3)+(i-.5)*.35,(d.joint_accuracy-base.joint_accuracy)*100,width=.35,label=labels[arm]);
    ax.set(xticks=range(3),xticklabels=base.index,xlabel='Seed',ylabel='Paired accuracy difference (pp)');ax.axhline(0,color='0.5');ax.legend();finish(fig,'F08')
    fig,ax=plt.subplots(figsize=(5.4,3.1))
    for arm in arms:
        d=s[(s.arm==arm)&(s.kind=='cumulative_best')].sort_values('budget');cost=[t[(t.arm==arm)&(t.epoch<=b)].elapsed_seconds.sum()/3600 for b in d.budget];ax.plot([0]+cost,[float(s[(s.arm=='historical')&(s.kind=='cumulative_best')].joint_accuracy_mean.iloc[0])*100]+list(d.joint_accuracy_mean*100),marker='o',label=labels[arm])
    ax.set(xlabel='Additional aggregate epoch time (MIG-hours)',ylabel='Selected joint accuracy (%)');ax.legend();finish(fig,'F09')
    for task in ['joint','alpha','q0']:
        fig,axs=plt.subplots(1,3,figsize=(9,3.1));
        for ax,arm in zip(axs,['historical']+arms):
            d=df[(df.arm==arm)&(df.kind=='cumulative_best')&(df.budget==(80 if arm=='historical' else 200))];cm=sum(conf[k][task] for k in d.checkpoint_sha256);im=ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues');ax.set_xlabel(labels[arm]+' predicted');ax.set_ylabel('True class');ax.xaxis.set_major_locator(MaxNLocator(5,integer=True));ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
        finish(fig,'F10_'+task)
    # Compact manuscript table, all values generated from the validated summary.
    lines=[r'\begin{tabular}{llrrrr}',r'\toprule',r'Arm & Budget & Top-1 & F1 & Top-5 & Within-1 \\',r'\midrule']
    for _,r in s[s.kind=='cumulative_best'].iterrows():
        vals=['{:.2f} $\\pm$ {:.2f}'.format(r[k+'_mean']*100,r[k+'_std']*100) for k in ['joint_accuracy','joint_macro_f1','joint_top5','joint_within1']];lines.append(' & '.join([labels[r.arm],str(r.budget)]+vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}'];(out/'selected_metrics.tex').write_text('\n'.join(lines)+'\n')
    d=groups(); b=d.loc['historical']; e=d.loc['exact']; r=d.loc['restart25'];
    (out/'scientific_report.md').write_text(f'''# T05-02: controlled extended-epoch training\n\nValidation only; three paired seeds; CLIP S4 E3, CE + physical MAE (lambda 0.5). Selection uses strict improvement in validation joint accuracy.\n\nHistorical selected accuracy: {b.joint_accuracy_mean*100:.2f} ± {b.joint_accuracy_std*100:.2f}%. Exact E200: {e.joint_accuracy_mean*100:.2f} ± {e.joint_accuracy_std*100:.2f}%. Restart25 E200: {r.joint_accuracy_mean*100:.2f} ± {r.joint_accuracy_std*100:.2f}%. Changes are {(e.joint_accuracy_mean-b.joint_accuracy_mean)*100:+.2f} and {(r.joint_accuracy_mean-b.joint_accuracy_mean)*100:+.2f} percentage points, respectively. Extended training did not materially improve selected joint accuracy in this experiment. Training/validation objective divergence is consistent with overfitting, particularly for Restart25. No causal claim about architecture is supported.\n\nLimitations: three seeds, repeated validation selection, historical source-jet overlap despite aggregate-disjoint splits; no held-out evaluation in T05-02. Epoch telemetry cost excludes job overhead and queue time. Confusion matrices pool the same validation samples across seeds and are descriptive only.\n''')
    (out/'supplementary.tex').write_text(r'''\subsection{Controlled extended-epoch training}'''+ '\n'+f'''We continued the CLIP S4 E3 classifier from epoch 80 to 200 using exact continuation and a learning-rate restart at 25\\% of the original rates, with three paired seeds. The validation-selected joint accuracy was {b.joint_accuracy_mean*100:.2f} $\\pm$ {b.joint_accuracy_std*100:.2f}\\% at the original budget, {e.joint_accuracy_mean*100:.2f} $\\pm$ {e.joint_accuracy_std*100:.2f}\\% for exact continuation, and {r.joint_accuracy_mean*100:.2f} $\\pm$ {r.joint_accuracy_std*100:.2f}\\% for Restart25 at 200 epochs. The additional budget provided little improvement in selected joint accuracy. Diverging training and validation objectives are consistent with increased overfitting, especially after restart. These comparisons are descriptive, validation-only, and subject to the documented historical source-jet overlap and limited seed count.\n''')
    (out/'figure_captions.md').write_text('\n'.join(['# Figure captions','F01: Mean recorded training and validation joint accuracy across three seeds.','F02: Mean original objective loss (CE + physical MAE).','F03: Recorded backbone learning rates, extended period only.','F04: Mean validation minus training objective.','F05: Selected accuracy and macro F1 by budget; error bars sample SD.','F06: Selected Top-k and Within-k metrics at final budget versus historical; sample SD.','F07: Selected marginal physical errors; sample SD.','F08: Paired selected joint accuracy changes at E200.','F09: Selected accuracy versus aggregate epoch telemetry time (excludes job overhead).','F10: Row-normalized pooled confusion matrices for historical and final selected models; same validation samples repeated across seeds.'])+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True,type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args();check(not args.output.exists(),'Output exists');args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'inputs';root.mkdir();extract(args.archive,root)
        stage=Path(tempfile.mkdtemp(prefix='.report-',dir=args.output.parent))
        try:report(root,stage);stage.rename(args.output)
        finally:
            if stage.exists():shutil.rmtree(stage)
if __name__=='__main__':main()
