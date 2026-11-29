"""Generate validation-only supplementary artifacts from accepted T05-01 results."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS = '42;123;2026'
STUDIES = {'t04_06_v2_production':40,'t04_07_loss_pilot':7,'t04_07_top4_production':28,'t04_10_single_head':32}
OBJECTIVES = ['CE','PhysMAE'] + [f'CE + {kind} ({w:g})' for kind in ('Ord','PhysMAE') for w in (.1,.5,1.)]
SYSTEMS = ['CLIP joint','SigLIP joint','CLIP α + CLIP Q0','CLIP α + SigLIP Q0','SigLIP α + CLIP Q0','SigLIP α + SigLIP Q0']
ROLES = ['clip_alpha','clip_q0','siglip_alpha','siglip_q0']

def require(ok, msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(root, manifest):
    data=json.loads((root/manifest).read_text()); seen=set()
    for item in data['artifacts']:
        p=(root/item['path']).resolve()
        require(p.is_relative_to(root.resolve()) and p not in seen, 'unsafe/duplicate artifact')
        require(p.is_file() and sha(p)==item['sha256'], f'checksum mismatch: {p}')
        seen.add(p)
    return data,len(seen)

def loss_label(raw, study):
    d=json.loads(raw); t=d.get('type')
    if not d:
        require(study=='t04_10_single_head','unexpected empty loss specification')
        return 'CE' # verified t04_10_training.py default criterion
    if t=='cross_entropy': return 'CE'
    if t=='physical_mae': return 'PhysMAE'
    if t in ('ce_ordinal','ce_physical_mae'):
        k='ordinal_weight' if t=='ce_ordinal' else 'mae_weight'
        w=float(d[k]); require(w in (.1,.5,1.),'unexpected loss weight')
        return f'CE + {"Ord" if t=="ce_ordinal" else "PhysMAE"} ({w:g})'
    raise ValueError(f'unknown loss {raw}')

def decorate(df):
    df=df.copy(); df['E']=df.moments.map(lambda x:len(json.loads(x)))
    require(all(json.loads(x)==list(range(1,e+1)) for x,e in zip(df.moments,df.E)),'noncumulative moments')
    df['objective']=[loss_label(x,s) for x,s in zip(df.loss_spec,df.study)]
    return df

def loss_matrix(h):
    base=h[h.study=='t04_06_v2_production']; loss=h[h.study.isin(['t04_07_loss_pilot','t04_07_top4_production'])].copy()
    keys=['model','strategy','E']; arch=loss[keys].drop_duplicates()
    require(len(arch)==5,'expected five loss architectures')
    refs=base.merge(arch,on=keys,validate='one_to_one'); require(len(refs)==5,'missing CE references')
    full=pd.concat([refs,loss],ignore_index=True)
    for _,g in full.groupby(keys): require(len(g)==8 and set(g.objective)==set(OBJECTIVES),'incomplete objective matrix')
    return full

def tex_escape(s):
    replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','α':r'$\alpha_s$','±':r'$\pm$','—':'--','−':'-'}
    return ''.join(replacements.get(c,c) for c in str(s))

def fmt(mean,sd,scale=1,decimals=2):
    if pd.isna(mean): return '—'
    require(np.isfinite(mean) and np.isfinite(sd),'nonfinite or incomplete summary')
    return f'{mean*scale:.{decimals}f} ± {sd*scale:.{decimals}f}'

def make_table(out,name,df,identity,metrics,caption):
    # Each metric is (column stem, display label, multiplier, decimal places).
    raw=df[identity+[f'{k}_{s}' for k,_,_,_ in metrics for s in ('mean','sd')]].copy()
    raw.to_csv(out/'tables/csv'/f'{name}.csv',index=False)
    display=df[identity].copy().fillna('—')
    for k,label,scale,dec in metrics:
        display[label]=[fmt(m,s,scale,dec) for m,s in zip(df[k+'_mean'],df[k+'_sd'])]
    headers=[str(c) for c in display.columns]; rows=[[str(v) for v in row] for row in display.itertuples(index=False,name=None)]
    md='| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(r)+' |\n' for r in rows)
    (out/'tables/markdown'/f'{name}.md').write_text(caption+'\n\n'+md,encoding='utf-8')
    # Chunk long tables to keep floats within a page. Standalone tabular fragments
    # are wrapped in table* with resizebox; no fixed numbering.
    chunks=[rows[i:i+20] for i in range(0,len(rows),20)]
    parts=[]
    for i,chunk in enumerate(chunks,1):
        cap=caption+(f' (part {i} of {len(chunks)})' if len(chunks)>1 else '')
        parts.append('\n'.join([r'\begin{table*}[t]',r'\centering',r'\caption{'+tex_escape(cap)+'}',r'\label{tab:t0501-'+name.replace('_','-')+f'-{i}'+'}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{'+'l'*len(identity)+'r'*len(metrics)+'}',r'\toprule',' & '.join(map(tex_escape,headers))+r' \\',r'\midrule',*[' & '.join(map(tex_escape,r))+r' \\' for r in chunk],r'\bottomrule',r'\end{tabular}}',r'\end{table*}']))
    (out/'tables/latex'/f'{name}.tex').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    return len(df)

def M(stem,label,scale=100,dec=2): return (stem,label,scale,dec)

def figures(out,a,s,h,loss,epochs,pc,paired,objective_runs):
    captions={}
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':120})
    def save(fig,name,caption):
        fig.tight_layout(); fig.savefig(out/'figures/pdf'/f'{name}.pdf',bbox_inches='tight'); fig.savefig(out/'figures/png'/f'{name}.png',dpi=300,bbox_inches='tight'); plt.close(fig); captions[name]=caption
    def bars(df,metrics,labels,name,caption,ylabel='Performance (%)',scale=100):
        fig,ax=plt.subplots(figsize=(max(5.5,len(df)*.85),3.1)); x=np.arange(len(df)); width=.8/len(metrics)
        for i,(k,label) in enumerate(metrics):
            v=df[k+'_mean'].to_numpy(float)*scale; sd=df[k+'_sd'].to_numpy(float)*scale; good=np.isfinite(v)&np.isfinite(sd)
            ax.bar(x[good]+(i-(len(metrics)-1)/2)*width,v[good],width,yerr=sd[good],capsize=2,label=label)
        ax.set_xticks(x); ax.set_xticklabels(labels,rotation=28,ha='right'); ax.set_ylabel(ylabel); ax.legend(frameon=False); save(fig,name,caption)
    bars(a,[('joint_accuracy','Accuracy'),('joint_macro_f1','Macro-F1')],a.system,'f01_joint_accuracy_f1','Joint accuracy and macro-F1 across six validation systems. Error bars denote sample SD across three seeds.')
    bars(a,[('alpha_accuracy','Alpha accuracy'),('alpha_macro_f1','Alpha F1'),('q0_accuracy','Q0 accuracy'),('q0_macro_f1','Q0 F1')],a.system,'f02_marginal_accuracy_f1','Marginal accuracy and macro-F1 across six validation systems; three-seed mean and sample SD.')
    bars(s,[('accuracy','Accuracy'),('macro_f1','Macro-F1')],s.system,'f03_specialists','Independent specialist validation performance; three-seed mean and sample SD.')
    for model,n in [('clip','f04'),('siglip','f05')]:
        d=h[(h.study=='t04_06_v2_production')&(h.model==model)]
        fig,axs=plt.subplots(1,3,figsize=(10,3),sharex=True)
        for ax,(metric,label) in zip(axs,[('val_joint_accuracy','Joint accuracy'),('val_alpha_macro_f1','Alpha macro-F1'),('val_q0_macro_f1','Q0 macro-F1')]):
            for strategy,g in d.groupby('strategy'):
                g=g.sort_values('E'); ax.errorbar(g.E,100*g[metric+'_mean'],yerr=100*g[metric+'_sd'],marker='o',capsize=2,label=strategy)
            ax.set_ylabel(label+' (%)'); ax.set_xlabel('Cumulative moments'); ax.set_xticks(range(1,6))
        axs[0].legend(frameon=False); save(fig,n+'_'+model+'_moments',f'{model.upper()} cumulative-moment ablation; mean and sample SD across three seeds.')
    for (model,strategy,e),g in loss.groupby(['model','strategy','E']):
        g=g.set_index('objective').loc[OBJECTIVES].reset_index(); bars(g,[('val_joint_accuracy','Joint accuracy'),('val_alpha_macro_f1','Alpha F1'),('val_q0_macro_f1','Q0 F1')],g.objective,f'f06_{model}_{strategy}_e{e}_loss',f'{model.upper()} {strategy}/E{e} loss ablation, including matched historical CE reference; mean and sample SD.')
    for (model,task),g in h[h.study=='t04_10_single_head'].groupby(['model','task']):
        g=g.set_index('objective').loc[OBJECTIVES].reset_index(); bars(g,[('val_accuracy','Accuracy'),('val_macro_f1','Macro-F1')],g.objective,f'f07_{model}_{task}_loss',f'{model.upper()} {task} loss ablation; mean and sample SD.')
    bars(pd.read_csv(a.attrs['loss_path']),[('alpha_ce','Alpha CE'),('q0_ce','Q0 CE'),('joint_nll','Joint NLL')],pd.read_csv(a.attrs['loss_path']).system,'f08_standardized_loss','Standardized validation losses (nats); joint NLL is not applicable to single-head specialists.','Loss (nats)',1)
    # Curves for the six selected roles, grouped by the exact Phase 3A run IDs.
    for role,g in objective_runs.groupby('role'):
        d=epochs[epochs.run_id.isin(g.run_id)]; require(d.run_id.nunique()==3,'curve run coverage')
        fig,ax=plt.subplots(figsize=(5.4,3.2))
        for metric,label in [('train_loss','Training'),('val_loss','Validation')]:
            v=d.groupby('epoch')[metric].agg(['mean','std','count']); require((v['count']==3).all(),'curve seed coverage')
            x=v.index.to_numpy(); m=v['mean'].to_numpy(); sd=v['std'].to_numpy(); ax.plot(x,m,label=label); ax.fill_between(x,m-sd,m+sd,alpha=.16)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Original objective loss'); ax.legend(frameon=False); save(fig,'f09_'+role+'_curves',f'{role}: original training and validation objective, mean and sample SD over the three selected runs. Different objectives are not directly comparable.')
    for name,g in pc[(pc.kind=='joint_system')&(pc.task=='joint')].groupby('system',sort=False):
        g=g.sort_values('class_index'); require(g.class_index.tolist()==list(range(35)),'joint heatmap classes')
        fig,ax=plt.subplots(figsize=(4.6,4)); im=ax.imshow(g.f1_mean.to_numpy().reshape(7,5)*100,vmin=0,vmax=100,cmap='viridis',aspect='auto'); ax.set_xticks(range(5));ax.set_xticklabels(['1.0','1.5','2.0','2.5','3.0']);ax.set_yticks(range(7));ax.set_yticklabels([f'{.2+i*.05:.2f}' for i in range(7)]);ax.set_xlabel(r'$Q_0$ (GeV)');ax.set_ylabel(r'$\alpha_s$');fig.colorbar(im,ax=ax,label='Per-class F1 (%)'); save(fig,'f10_'+str(SYSTEMS.index(name)+1)+'_joint_f1',f'{name}: mean per-class joint F1 across three seeds, arranged by physical parameter pair.')
    for task in ('alpha','q0'):
        d=pc[(pc.kind=='joint_system')&(pc.task==task)]; fig,ax=plt.subplots(figsize=(6.5,3.5))
        for name,g in d.groupby('system',sort=False):
            g=g.sort_values('class_index'); ax.errorbar(g.class_index,100*g.f1_mean,yerr=100*g.f1_sd,marker='o',capsize=2,label=name)
        ax.set_xticks(range(7 if task=='alpha' else 5)); ax.set_xticklabels([f'{.2+i*.05:.2f}' for i in range(7)] if task=='alpha' else ['1.0','1.5','2.0','2.5','3.0']); ax.set_xlabel(r'$\alpha_s$' if task=='alpha' else r'$Q_0$ (GeV)');ax.set_ylabel('Per-class F1 (%)');ax.legend(frameon=False,fontsize=7,ncol=2);save(fig,'f11_'+task+'_f1',f'Per-class {task} F1 for the six systems; mean and sample SD.')
    bars(paired,[('joint_accuracy','Joint accuracy'),('joint_macro_f1','Joint F1')],paired.system,'f12_paired_differences','Paired differences relative to CLIP joint; mean and sample SD, not confidence intervals.','Difference (percentage points)')
    return captions

def generate(root,output):
    root=Path(root).resolve(); output=Path(output).resolve()
    require(output.parent==root and output.name.startswith('phase3c') and not output.exists(),'output must be a new phase3c directory under results root')
    ar=root/'phase3a'; br=root/'phase3b'; av=ar/'evaluation/val'; bh=br/'historical'
    am,an=verify(ar,'evaluation/val/evaluation_manifest.json'); bm,bn=verify(br,'recovery_manifest.json')
    require(an==38 and bn==13 and am['split']=='val' and am['test_evaluated'] is False and am['seeds']==[42,123,2026] and am['samples_per_seed']==1400,'unexpected input manifest')
    require(bm['eligible']==321 and bm['duplicate_seed_groups']==0,'unexpected historical manifest')
    require(json.loads((ar/'audit/historical_regression.json').read_text())['status']=='PASS','phase3a regression')
    def read(name,n):
        df=pd.read_csv(av/(name+'.csv')); require(len(df)==n and (df.n_seeds==3).all() and (df.seeds==SEEDS).all(),f'coverage: {name}'); return df
    a=read('summary_mean_sd',6); s=read('specialist_summary_mean_sd',4); l=read('loss_summary_mean_sd',10); o=read('original_objective_summary',6); pc=read('per_class_summary',306); paired=read('paired_seed_summary',5)
    require(set(a.system)==set(SYSTEMS) and set(s.system)==set(ROLES),'system identities')
    a.attrs['loss_path']=str(av/'loss_summary_mean_sd.csv')
    h=decorate(pd.read_csv(bh/'summary.csv')); require(len(h)==107 and h.groupby('study').size().to_dict()==STUDIES and (h.status=='complete').all() and (h.n_runs==3).all() and (h.seeds==SEEDS).all(),'historical coverage')
    per=pd.read_csv(bh/'per_run_metrics.csv'); epochs=pd.read_csv(bh/'epoch_metrics.csv'); require(len(per)==321 and len(epochs)==37200 and not per.duplicated(['run_id','seed']).any() and not epochs.duplicated(['run_id','seed','epoch']).any(),'run/epoch coverage')
    require((per.validation_sha256==am['split_sha256']).all(),'historical split hash')
    loss=loss_matrix(h); single=h[h.study=='t04_10_single_head']; base=h[h.study=='t04_06_v2_production']
    for _,g in single.groupby(['model','task']): require(len(g)==8 and set(g.objective)==set(OBJECTIVES),'specialist objective coverage')
    # Recheck 240 original T04-06 summary values and 126 cross-phase values.
    refpath=root.parent/'t04_06/manuscript/t04_06_summary_40_configs.csv'; old=pd.read_csv(refpath); old['E']=old.moments.str[1:].astype(int)
    match=old.merge(base,on=['model','strategy','E'],validate='one_to_one'); require(len(old)==len(match)==40 and (match.n_seeds==match.n_runs).all(),'reference coverage')
    diffs=[]
    for head in ('alpha','q0','joint'):
        for stat in ('mean','sd'):
            delta=np.abs(match[f'{head}_{stat}_pct']-100*match[f'val_{head}_accuracy_{stat}']); require(np.isfinite(delta).all() and (delta<=1e-8).all(),'historical summary regression'); diffs.extend(delta.tolist())
    runs=pd.read_csv(av/'original_objective_per_seed.csv'); m=runs.merge(per,on=['run_id','seed'],suffixes=('_a','_b'),validate='one_to_one'); require(len(m)==len(runs)==18,'selected run match')
    cross=0
    for key in ('train_loss','val_loss','val_alpha_accuracy','val_q0_accuracy','val_joint_accuracy','val_alpha_macro_f1','val_q0_macro_f1','val_accuracy','val_macro_f1'):
        x,y=m['history_'+key],m[key]; require(x.notna().equals(y.notna()),'cross-phase availability'); good=x.notna(); require(np.allclose(x[good],y[good],rtol=0,atol=1e-10),'cross-phase metric'); cross+=int(good.sum())
    for key in ('selected_epoch','completed_epochs'):
        require((m[key+'_a']==m[key+'_b']).all(),'cross-phase epoch');cross+=len(m)
    require(cross==126,'cross-phase count')
    for key in ('config_sha256','history_sha256','checkpoint'):
        require((m[key+'_a']==m[key+'_b']).all(),f'cross-phase provenance {key}')
    temp=Path(tempfile.mkdtemp(prefix='.phase3c-',dir=root))
    try:
        for d in ('tables/csv','tables/latex','tables/markdown','figures/pdf','figures/png','supplementary','audit'): (temp/d).mkdir(parents=True)
        counts={}; common='Validation mean and sample SD across seeds 42, 123, and 2026. '
        def table(name,d,ids,metrics,caption): counts[name]=make_table(temp,name,d,ids,metrics,common+caption)
        jm=[M(f'{task}_{metric}',f'{label} {metric.replace("macro_f1","F1").replace("accuracy","Acc.")} (%)') for task,label in [('alpha','Alpha'),('q0','Q0'),('joint','Joint')] for metric in ('accuracy','macro_f1')]
        sm=[M('accuracy','Acc. (%)'),M('macro_f1','F1 (%)')]
        hm=[M('val_'+k,label,scale,dec) for k,label,scale,dec in jm if k!='joint_macro_f1']
        losses=[M('train_loss','Train objective',1,4),M('val_loss','Val. objective',1,4),M('selected_epoch','Selected epoch',1,1)]
        table('sa_joint',a,['system'],jm,'Accuracy and macro-F1 for joint systems.')
        table('sb_specialists',s,['system','task'],sm+[M('top2','Top-2 (%)'),M('top3','Top-3 (%)'),M('within1','Within-1 (%)'),M('mae_physical','Physical MAE',1,4),M('rmse_physical','Physical RMSE',1,4)],'Independent specialists. Physical errors use each parameter’s units.')
        for name,d,ids,metrics in [('sc_strategy',base,['model','strategy','E'],hm),('sd_loss',loss,['model','strategy','E','objective'],hm),('se_specialist_loss',single,['model','task','strategy','E','objective'],[M('val_accuracy','Acc. (%)'),M('val_macro_f1','F1 (%)')])]:
            table(name+'_performance',d,ids,metrics,'Historical selected-epoch classification performance. Joint F1 was not logged historically.')
            table(name+'_objectives',d,ids,losses,'Original selected-epoch objectives; values from different loss formulations are not directly comparable.')
        table('sf_standardized_ce',l,['kind','system'],[M('alpha_ce','Alpha CE',1,4),M('q0_ce','Q0 CE',1,4),M('joint_nll','Joint NLL',1,4)],'Standardized validation losses in nats; missing entries are not applicable.')
        role_specs=runs.groupby('role').loss_spec_json.apply(lambda x: sorted(set(x)))
        require(all(len(v)==1 for v in role_specs),'inconsistent selected objectives')
        o=o.copy(); o['objective']=o.role.map(lambda r:loss_label(role_specs[r][0],'t04_10_single_head' if not r.endswith('_joint') else 'joint'))
        table('sg_original_objective',o,['role','objective'],[M('history_train_loss','Training loss',1,4),M('history_val_loss','Validation loss',1,4),M('selected_epoch','Selected epoch',1,1),M('completed_epochs','Completed epochs',1,0)],'Original selected-epoch objective, not a common cross-model loss.')
        table('sh_joint_tolerance',a,['system'],[M('joint_top'+str(k),f'Top-{k} (%)') for k in (1,2,3,5)]+[M('joint_within'+str(k),f'Within-{k} (%)') for k in (1,2)],'Joint ranking and ordinal tolerance.')
        for task in ('alpha','q0'):
            table('sh_'+task+'_errors',a,['system'],[M(task+'_'+k,label,1,4) for k,label in [('mae_class_steps','Step MAE'),('rmse_class_steps','Step RMSE'),('mae_physical','Physical MAE'),('rmse_physical','Physical RMSE'),('normalized_mae_physical','Norm. MAE'),('normalized_rmse_physical','Norm. RMSE')]],f'{task} errors; normalized by physical parameter range.')
        table('si_paired',paired,['system','reference'],[M(k,label.replace('(%)','(pp)'),scale,dec) for k,label,scale,dec in jm]+[M('joint_nll','Delta NLL',1,4)],'Paired differences relative to CLIP joint; not confidence intervals.')
        table('sj_per_class',pc,['kind','system','task','class_label'],[M('precision','Precision (%)'),M('recall','Recall (%)'),M('f1','F1 (%)'),M('support','Support',1,0)],'Per-class metrics; support is per seed, not pooled.')
        # Full numerical historical table retained in addition to presentation panels.
        h.to_csv(temp/'tables/csv'/'historical_full_summary.csv',index=False)
        caps=figures(temp,a,s,h,loss,epochs,pc,paired,runs)
        (temp/'supplementary/figure_captions.tex').write_text('\n\n'.join(r'\begin{figure*}[t]'+'\n'+r'\centering'+'\n'+r'\includegraphics[width=0.95\textwidth]{figures/pdf/'+name+'.pdf}'+'\n'+r'\caption{'+tex_escape(cap)+'}'+'\n'+r'\label{fig:t0501-'+name.replace('_','-')+'}'+'\n'+r'\end{figure*}' for name,cap in caps.items())+'\n',encoding='utf-8')
        text=r'''\section{Extended Validation Evaluation}
All results use the predefined validation split (1,400 aggregates per seed). No held-out test evaluation was performed in this extension. We report the mean and sample standard deviation across seeds 42, 123, and 2026. Macro-F1 uses explicit class labels and zero for undefined precision or recall. Balanced support makes weighted F1 equal to macro-F1; micro-F1 equals accuracy. Joint classes use the Cartesian product of the seven $\alpha_s$ and five $Q_0$ classes. Historical joint F1 is unavailable from epoch logs and is not imputed. The selected systems have exact joint F1 computed from cached logits. Historical multi-head checkpoints are selected by validation joint accuracy, and specialists by validation macro-F1. Ties use the earliest epoch. Standardized CE and joint NLL use natural logarithms; joint NLL is the sum of the two marginal CE values. Original objective losses are reported separately and are not directly comparable across different formulations. The CE references for the multi-head loss ablation reuse matched T04-06 runs. The specialist default criterion is CE. Paired differences are descriptive, not significance tests.
'''
        text+='\n'.join(r'\input{tables/latex/'+name+'.tex}' for name in counts)+'\n'+r'\input{supplementary/figure_captions.tex}'+'\n'
        (temp/'supplementary/extended_evaluation.tex').write_text(text,encoding='utf-8')
        audit=dict(status='PASS',input_artifacts=an+bn,historical_comparisons=len(diffs),historical_max_difference=max(diffs),cross_phase_comparisons=cross,tables=counts,figure_pairs=len(caps),scope='validation only',limitations=['historical joint F1 unavailable outside selected cached systems','table numbering and layout require manuscript integration review'])
        (temp/'audit/reporting_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        verify(ar,'evaluation/val/evaluation_manifest.json');verify(br,'recovery_manifest.json')
        manifest=dict(audit,input_manifests={str(p.relative_to(root.parent)):sha(p) for p in (av/'evaluation_manifest.json',br/'recovery_manifest.json',refpath)},artifacts=[dict(path=str(p.relative_to(temp)),sha256=sha(p)) for p in sorted(temp.rglob('*')) if p.is_file()]); (temp/'reporting_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        require(not output.exists(),'output already exists'); temp.rename(output)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    print(json.dumps(audit,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('results/t05_01'));p.add_argument('--output',type=Path,default=Path('results/t05_01/phase3c'));args=p.parse_args();generate(args.root,args.output)
if __name__=='__main__':main()
