"""Build the supplementary-only publication extension from accepted Phase 3C artifacts.
No model inference or mutation of inputs. Python 3.9+, pandas, numpy, matplotlib.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SYSTEMS=['CLIP joint','SigLIP joint','CLIP α + CLIP Q0','CLIP α + SigLIP Q0','SigLIP α + CLIP Q0','SigLIP α + SigLIP Q0']
SHORT=['CLIP joint','SigLIP joint','CLIP + CLIP','CLIP + SigLIP','SigLIP + CLIP','SigLIP + SigLIP']
ROLE={'clip_joint':r'CLIP joint','siglip_joint':r'SigLIP joint','clip_alpha':r'CLIP $\alpha_s$','siglip_alpha':r'SigLIP $\alpha_s$','clip_q0':r'CLIP $Q_0$','siglip_q0':r'SigLIP $Q_0$'}
MODELS={'clip':'CLIP','siglip':'SigLIP'}
TASKS={'alpha_only':r'$\alpha_s$','q0_only':r'$Q_0$','alpha':r'$\alpha_s$','q0':r'$Q_0$'}
OBJECTIVES=['CE','PhysMAE','CE + Ord (0.1)','CE + Ord (0.5)','CE + Ord (1)','CE + PhysMAE (0.1)','CE + PhysMAE (0.5)','CE + PhysMAE (1)']
OBJSHORT=['CE','PM','O0.1','O0.5','O1.0','P0.1','P0.5','P1.0']
COLORS=['#326eaa','#d88732','#2a927e','#8a6ca8']
EXPECTED_MANIFEST_SHA256='92bebbf10bcbef5b6201479080818bb6a9e387b02cde8d1a64f06dc2550fee49'

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(root):
    path=root/'reporting_manifest.json'
    if digest(path)!=EXPECTED_MANIFEST_SHA256:
        raise ValueError('Input manifest is not the accepted Phase 3C reporting manifest')
    manifest=json.loads(path.read_text())
    assert manifest['status']=='PASS' and len(manifest['artifacts'])==109
    for item in manifest['artifacts']:
        p=root/item['path']; assert p.is_file() and digest(p)==item['sha256'], str(p)
    return manifest

def system(x):
    return ROLE.get(x,x.replace(' α',r' $\alpha_s$').replace(' Q0',r' $Q_0$'))
def objective(x):
    if x=='PhysMAE':return 'PM'
    if x=='CE':return 'CE'
    name,weight=x.rsplit(' (',1)
    return name.replace('PhysMAE','PM').replace(' + ','+')+'$_{'+f'{float(weight[:-1]):.1f}'+'}$'
def fmt(row,k,scale=1,dec=2):
    a,b=row[k+'_mean'],row[k+'_sd']
    if pd.isna(a):return '--'
    assert np.isfinite(a) and np.isfinite(b)
    return f'${a*scale:.{dec}f}\\pm{b*scale:.{dec}f}$'
def identity(r,k):
    x=r[k]
    if k=='model':return MODELS[x]
    if k=='E':return f'E{int(x)}'
    if k=='task':return TASKS[x]
    if k in ('role','system','reference'):return system(x)
    if k=='objective':return objective(x)
    if k=='kind':return {'joint_system':'Joint system','specialist':'Specialist'}[x]
    return str(x)
def ordered(d):
    d=d.copy()
    if 'role' in d and 'model' not in d:
        return d.assign(_role_order=d.role.map({v:i for i,v in enumerate(ROLE)})).sort_values('_role_order')
    if 'objective' in d:d['_order']=d.objective.map({v:i for i,v in enumerate(OBJECTIVES)})
    keys=[k for k in ['model','task','strategy','E','_order'] if k in d]
    return d.sort_values(keys) if keys else d

def table(out,name,d,caption,ids,metrics,parts=None):
    # (metric key, human-readable header, scale, decimals)
    files=[]
    for suffix,g in (parts or [('',d)]):
        g=ordered(g); label='tab:t0501-'+name+('-'+suffix if suffix else '')
        header=[{'model':'Encoder','strategy':'Strategy','E':'Input','task':'Task','objective':'Loss','system':'System','role':'Model/task','kind':'Type'}[k] for k in ids]+[m[1] for m in metrics]
        lines=[r'\begin{table*}[!tp]',r'\centering',r'\caption{'+caption+((' '+MODELS[suffix]+'.') if suffix in MODELS else '')+'}',r'\label{'+label+'}',r'\small',r'\setlength{\tabcolsep}{3pt}',r'\tfit{%',r'\begin{tabular}{@{}'+'l'*len(ids)+'r'*len(metrics)+'@{}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule']
        for _,r in g.iterrows(): lines.append(' & '.join([identity(r,k) for k in ids]+[fmt(r,k,s,n) for k,_,s,n in metrics])+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}%',r'}',r'\end{table*}']
        path=out/'sec/t05_01'/f'{name}{"_"+suffix if suffix else ""}.tex';path.write_text('\n'.join(lines)+'\n');files.append((path.stem,label))
    return files

def generate_tables(out,D):
    common=r'Entries are means $\pm$ sample SD across seeds 42, 123, and 2026.'
    pct=lambda k,h:(k,h,100,2)
    raw=lambda k,h:(k,h,1,4)
    epoch=lambda k,h:(k,h,1,1)
    marginal=[pct('val_alpha_accuracy',r'$\alpha_s$ acc.'),pct('val_alpha_macro_f1',r'$\alpha_s$ F1'),pct('val_q0_accuracy',r'$Q_0$ acc.'),pct('val_q0_macro_f1',r'$Q_0$ F1'),pct('val_joint_accuracy','Joint acc.')]
    objective_metrics=[raw('train_loss','Train loss'),raw('val_loss','Val. loss'),epoch('selected_epoch','Selected epoch')]
    split=lambda d:[(m,d[d.model==m]) for m in MODELS]
    result={}
    def add(name,cap,ids,metrics,by_model=False):
        d=D[name];result[name]=table(out,name,d,cap+' '+common,ids,metrics,split(d) if by_model else None)
    add('sc_strategy_performance',r'Full T04-06 strategy--moment matrix: validation accuracy and macro-F1 (\%). All runs use CE; joint F1 was not logged.',['model','strategy','E'],marginal,True)
    add('sc_strategy_objectives','T04-06 original objective at each joint-accuracy-selected checkpoint (80 epochs per run).',['model','strategy','E'],objective_metrics,True)
    add('sd_loss_performance',r'Full T04-07 multi-head loss comparison, including the five matched T04-06 CE references. Validation accuracy and macro-F1 (\%). PM denotes expected physical MAE; Ord denotes ordinal CDF loss; subscripts are $\lambda$.',['model','strategy','E','objective'],marginal,True)
    add('sd_loss_objectives','Original multi-head training and validation objectives at selected checkpoints. Different objective formulations are not directly comparable.',['model','strategy','E','objective'],objective_metrics,True)
    add('se_specialist_loss_performance',r'Full T04-10 single-head loss comparison: validation accuracy and macro-F1 (\%). The baseline CE trajectories continue from 80 to 200 epochs; the other objectives use fresh 200-epoch runs.',['model','task','strategy','E','objective'],[pct('val_accuracy','Acc.'),pct('val_macro_f1','Macro-F1')],True)
    add('se_specialist_loss_objectives','Original T04-10 objectives at task-macro-F1-selected checkpoints (200 epochs).',['model','task','strategy','E','objective'],objective_metrics,True)
    add('sa_joint',r'Extended classification results for the six T04-11 systems (\%). Compositions reuse the same marginal specialist predictions.',['system'],[pct('alpha_accuracy',r'$\alpha_s$ acc.'),pct('alpha_macro_f1',r'$\alpha_s$ F1'),pct('q0_accuracy',r'$Q_0$ acc.'),pct('q0_macro_f1',r'$Q_0$ F1'),pct('joint_accuracy','Joint acc.'),pct('joint_macro_f1','Joint F1')])
    add('sb_specialists',r'Selected specialists: accuracy, macro-F1, Top-2/3 and Within-1 (\%), physical MAE and RMSE (dimensionless $\alpha_s$ or GeV for $Q_0$).',['system'],[pct('accuracy','Acc.'),pct('macro_f1','Macro-F1'),pct('top2','Top-2'),pct('top3','Top-3'),pct('within1','Within-1'),raw('mae_physical','MAE'),raw('rmse_physical','RMSE')])
    add('sf_standardized_ce',r'Standardized validation cross-entropy (CE) and joint negative log-likelihood (NLL), in nats. Dashes indicate inapplicable quantities.',['system'],[raw('alpha_ce',r'$\alpha_s$ CE'),raw('q0_ce',r'$Q_0$ CE'),raw('joint_nll','Joint NLL')])
    add('sg_original_objective','Original selected-epoch training and validation objective values for the six trained models. These losses use their respective training formulations.',['role','objective'],[raw('history_train_loss','Train loss'),raw('history_val_loss','Val. loss'),epoch('selected_epoch','Selected epoch'),epoch('completed_epochs','Budget')])
    add('sh_joint_tolerance',r'Joint ranked prediction and ordinal tolerance (\%). Within-$k$ requires both class-index errors to be at most $k$.',['system'],[pct('joint_top'+str(k),'Top-'+str(k)) for k in [1,2,3,5]]+[pct('joint_within'+str(k),'Within-'+str(k)) for k in [1,2]])
    for task,latex,unit in [('alpha',r'$\alpha_s$','dimensionless'),('q0',r'$Q_0$','GeV')]:
        add('sh_'+task+'_errors',r'Error magnitudes for '+latex+r'. Class-step errors are in index units, physical errors in '+unit+r', normalized errors divide by the physical range (0.30 for $\alpha_s$, 2 GeV for $Q_0$).',['system'],[raw(task+'_mae_class_steps','Step MAE'),raw(task+'_rmse_class_steps','Step RMSE'),raw(task+'_mae_physical','Phys. MAE'),raw(task+'_rmse_physical','Phys. RMSE'),raw(task+'_normalized_mae_physical','Norm. MAE'),raw(task+'_normalized_rmse_physical','Norm. RMSE')])
    add('si_paired',r'Paired-seed differences relative to CLIP joint (comparator minus reference): classification in percentage points, NLL in nats. Descriptive comparisons, not significance tests.',['system'],[pct('alpha_accuracy',r'$\Delta\alpha_s$ acc.'),pct('alpha_macro_f1',r'$\Delta\alpha_s$ F1'),pct('q0_accuracy',r'$\Delta Q_0$ acc.'),pct('q0_macro_f1',r'$\Delta Q_0$ F1'),pct('joint_accuracy',r'$\Delta$ joint acc.'),pct('joint_macro_f1',r'$\Delta$ joint F1'),raw('joint_nll',r'$\Delta$ NLL')])
    return result

def bars(ax,d,metrics,labels,percent=True):
    x=np.arange(len(d)); width=.78/len(metrics);scale=100 if percent else 1
    for j,(k,label) in enumerate(metrics):
        ax.bar(x+(j-(len(metrics)-1)/2)*width,d[k+'_mean']*scale,width,yerr=d[k+'_sd']*scale,capsize=2,label=label,color=COLORS[j],error_kw={'elinewidth':.8,'capthick':.8})
    ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    if percent:ax.set_ylim(bottom=0);ax.set_ylabel('Score (%)')
    else:ax.set_ylim(bottom=0);ax.set_ylabel('Loss (nats)')

def panel(ax,txt):ax.text(.0,1.025,txt,transform=ax.transAxes,ha='left',va='bottom',fontsize=9,fontweight='semibold')
def legend(fig,ax,n=3):
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.995),ncol=n,frameon=False,fontsize=8)
def save(fig,out,name):
    for ext in ['pdf','png']:fig.savefig(out/'figures/t05_01'/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
def generate_figures(out,D,root):
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white','font.family':'DejaVu Sans'})
    a=D['sa_joint'].set_index('system').loc[SYSTEMS].reset_index()
    fig,ax=plt.subplots(figsize=(7.0,2.8));bars(ax,a,[('joint_accuracy','Accuracy'),('joint_macro_f1','Macro-F1')],[x.replace(' + ',' +\n') for x in SHORT]);legend(fig,ax,2);fig.subplots_adjust(top=.85,bottom=.2);save(fig,out,'joint_accuracy_f1')
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.85));
    for ax,task,lab in zip(axs,['alpha','q0'],[r'(a) $\alpha_s$',r'(b) $Q_0$']):
        # Four distinct predictors, preserving joint and single-task distinction.
        ix=[0,1,2,4] if task=='alpha' else [0,1,2,3]
        bars(ax,a.iloc[ix],[(task+'_accuracy','Accuracy'),(task+'_macro_f1','Macro-F1')],['CLIP\njoint','SigLIP\njoint','CLIP\nexpert','SigLIP\nexpert']);panel(ax,lab);ax.set_ylim(0,55)
    legend(fig,axs[0],2);fig.subplots_adjust(top=.8,bottom=.19,wspace=.3);save(fig,out,'marginal_accuracy_f1')
    d=D['sc_strategy_performance'];fig,axs=plt.subplots(2,3,figsize=(7.15,4.8),sharex=True,sharey='col')
    for i,m in enumerate(MODELS):
        for j,(key,lab) in enumerate([('val_alpha_macro_f1',r'$\alpha_s$ macro-F1'),('val_q0_macro_f1',r'$Q_0$ macro-F1'),('val_joint_accuracy','Joint accuracy')]):
            ax=axs[i,j]
            for k,s in enumerate(['S1','S2','S3','S4']):
                g=d[(d.model==m)&(d.strategy==s)].sort_values('E');ax.errorbar(g.E,g[key+'_mean']*100,yerr=g[key+'_sd']*100,marker='o',ms=3,capsize=2,linewidth=1.2,color=COLORS[k],label=s)
            ax.set_xticks(range(1,6),[f'E{k}' for k in range(1,6)]);ax.grid(alpha=.15);panel(ax,f'({chr(97+i*3+j)}) {MODELS[m]}');ax.set_ylabel(lab+' (%)');ax.set_ylim(bottom=0)
    legend(fig,axs[0,0],4);fig.subplots_adjust(top=.84,bottom=.09,wspace=.48,hspace=.58);save(fig,out,'moment_ablation')
    for name,keys,metrics,shape in [('multihead_loss_ablation',['model','strategy','E'],[('val_alpha_macro_f1',r'$\alpha_s$ F1'),('val_q0_macro_f1',r'$Q_0$ F1'),('val_joint_accuracy','Joint acc.')],(3,2)),('specialist_loss_ablation',['model','task','strategy','E'],[('val_accuracy','Accuracy'),('val_macro_f1','Macro-F1')],(2,2))]:
        d=D['sd_loss_performance' if name.startswith('multi') else 'se_specialist_loss_performance'];fig,axs=plt.subplots(*shape,figsize=(7.2,2.25*shape[0]+.4),squeeze=False)
        for i,(ids,g) in enumerate(d.groupby(keys,sort=True)):
            ax=axs.flat[i];g=g.set_index('objective').loc[OBJECTIVES].reset_index();bars(ax,g,metrics,OBJSHORT);ax.tick_params(axis='x',labelsize=7.2);ax.set_ylim(0,60);label=MODELS[ids[0]]+' '+('/'.join([ids[-2],f'E{ids[-1]}']));
            if len(ids)==4:label+= ' '+TASKS[ids[1]]
            panel(ax,f'({chr(97+i)}) '+label)
        for j in range(i+1,len(axs.flat)):axs.flat[j].axis('off')
        legend(fig,axs.flat[0],3);fig.subplots_adjust(top=.89,bottom=.08,hspace=.83,wspace=.30);save(fig,out,name)
    d=D['sf_standardized_ce'];fig,axs=plt.subplots(1,2,figsize=(7.1,3.0));j=d[d.kind=='joint_system'].set_index('system').loc[SYSTEMS].reset_index();bars(axs[0],j,[('joint_nll','Joint NLL')],['CJ','SJ','C+C','C+S','S+C','S+S'],False);panel(axs[0],'(a) Joint systems');axs[0].set_ylabel('Joint NLL (nats)');
    for patch in axs[0].patches:patch.set_facecolor(COLORS[2])

    # Distinct heads from selected joint and expert models, grouped by task.
    for k,task in enumerate(['alpha','q0']):
        roles=['clip_'+task,'siglip_'+task]; vals=pd.concat([j.iloc[:2],d.set_index('system').loc[roles].reset_index()]);x=np.arange(4);axs[1].bar(x+(k-.5)*.35,vals[task+'_ce_mean'],.35,yerr=vals[task+'_ce_sd'],capsize=2,color=COLORS[k],label=[r'$\alpha_s$ CE',r'$Q_0$ CE'][k],error_kw={'elinewidth':.8})
    axs[1].set_xticks(range(4),['CLIP\njoint','SigLIP\njoint','CLIP\nexpert','SigLIP\nexpert']);axs[1].set_ylabel('Loss (nats)');axs[1].grid(axis='y',alpha=.18);panel(axs[1],'(b) Distinct marginal predictors');legend(fig,axs[1],2);fig.subplots_adjust(top=.82,bottom=.2,wspace=.35);save(fig,out,'standardized_losses')
    pc=D['sj_per_class'];fig,axs=plt.subplots(2,3,figsize=(7.2,5.3));fig.subplots_adjust(left=.09,right=.89,bottom=.08,top=.93,hspace=.42,wspace=.30)
    for i,(ax,sys) in enumerate(zip(axs.flat,SYSTEMS)):
        g=pc[(pc.kind=='joint_system')&(pc.task=='joint')&(pc.system==sys)].copy(); coords=g.class_label.str.split('/',expand=True).astype(float);g['a']=coords[0];g['q']=coords[1];mat=g.pivot(index='a',columns='q',values='f1_mean').sort_index().sort_index(axis=1)*100;assert mat.shape==(7,5) and np.isfinite(mat).all().all()
        im=ax.imshow(mat,origin='upper',vmin=0,vmax=100,cmap='viridis',aspect='auto');ax.set_xticks(range(5),[f'{v:.1f}' for v in mat.columns]);ax.set_yticks(range(7),[f'{v:.2f}' for v in mat.index]);ax.set_xlabel(r'$Q_0$ (GeV)' if i>=3 else '');ax.set_ylabel(r'$\alpha_s$' if i%3==0 else '');panel(ax,f'({chr(97+i)}) '+SHORT[i]);
        for y in range(7):
            for x in range(5):v=mat.iloc[y,x];ax.text(x,y,f'{v:.0f}',ha='center',va='center',fontsize=6.5,color='black' if v>55 else 'white')
    cb=fig.colorbar(im,cax=fig.add_axes([.92,.15,.018,.72]));cb.set_label('Joint class F1 (%)');save(fig,out,'joint_f1_heatmaps')
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.85));
    for i,(ax,task) in enumerate(zip(axs,['alpha','q0'])):
        for k,sys in enumerate([SYSTEMS[0],SYSTEMS[1],SYSTEMS[2],SYSTEMS[4] if task=='alpha' else SYSTEMS[3]]):
            g=pc[(pc.kind=='joint_system')&(pc.task==task)&(pc.system==sys)].copy();g['value']=g.class_label.astype(float);g=g.sort_values('value');ax.errorbar(g.value,g.f1_mean*100,yerr=g.f1_sd*100,marker='o',ms=3,capsize=2,color=COLORS[k],label=['CLIP joint','SigLIP joint','CLIP expert','SigLIP expert'][k]);
        ax.set_xlabel(r'$\alpha_s$' if task=='alpha' else r'$Q_0$ (GeV)');ax.set_ylabel('Class F1 (%)');ax.set_ylim(0,100);ax.grid(alpha=.15);panel(ax,'(a)' if i==0 else '(b)')
    legend(fig,axs[0],4);fig.subplots_adjust(top=.80,bottom=.17,wspace=.32);save(fig,out,'marginal_f1')
    d=D['si_paired'].set_index('system').loc[SYSTEMS[1:]].reset_index();fig,axs=plt.subplots(1,2,figsize=(7.1,2.9));y=np.arange(5)
    for k,key in enumerate(['joint_accuracy','joint_macro_f1']):axs[0].errorbar(d[key+'_mean']*100,y+(k-.5)*.20,xerr=d[key+'_sd']*100,fmt='o',color=COLORS[k],capsize=2,label=['Accuracy','Macro-F1'][k]);
    axs[1].errorbar(d.joint_nll_mean,y,xerr=d.joint_nll_sd,fmt='o',color=COLORS[2],capsize=2)
    for ax in axs:ax.axvline(0,color='.5',linewidth=.8);ax.set_yticks(y);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    axs[0].set_yticklabels(SHORT[1:]);axs[1].set_yticklabels([]);axs[0].set_xlabel('Difference (percentage points)');axs[1].set_xlabel('NLL difference (nats)');panel(axs[0],'(a) Joint classification');panel(axs[1],'(b) Joint NLL');legend(fig,axs[0],2);fig.subplots_adjust(top=.8,left=.2,bottom=.17,wspace=.25);save(fig,out,'paired_differences')
    # Exact existing vector curves are reused because Phase 3C does not contain epoch data.
    for role in ROLE:
        for ext in ['pdf','png']:
            src=root/'figures'/ext/f'f09_{role}_curves.{ext}';shutil.copyfile(src,out/'figures/t05_01'/f'curve_{role}.{ext}')

def build(root,out):
    manifest=verify(root)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        p=Path(td)/'publication';(p/'sec/t05_01').mkdir(parents=True);(p/'figures/t05_01').mkdir(parents=True)
        D={x.stem:pd.read_csv(x) for x in (root/'tables/csv').glob('*.csv')}
        for name,n in manifest['tables'].items():assert len(D[name])==n
        tables=generate_tables(p,D);generate_figures(p,D,root)
        section=Path(__file__).with_name('publication_extension.tex');shutil.copyfile(section,p/'sec/X_suppl_t05_01_extended.tex')
        # The input declarations in the source must exactly match generated table files.
        text=(p/'sec/X_suppl_t05_01_extended.tex').read_text()
        for items in tables.values():
            for stem,_ in items:assert r'\input{sec/t05_01/'+stem+'}' in text, stem
        files=[{'path':str(x.relative_to(p)),'sha256':digest(x)} for x in sorted(p.rglob('*')) if x.is_file()]
        (p/'publication_manifest.json').write_text(json.dumps({'status':'PASS','input_manifest_sha256':digest(root/'reporting_manifest.json'),'input_artifacts':109,'table_files':sum(map(len,tables.values())),'refined_figure_pairs':len(list((p/'figures/t05_01').glob('*.pdf')))-6,'reused_curve_pairs':6,'artifacts':files},indent=2)+'\n')
        p.rename(out)
    print((out/'publication_manifest.json').read_text())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path('results/t05_01/phase3c'));parser.add_argument('--output',type=Path,default=Path('results/t05_01/phase3d'));args=parser.parse_args();build(args.input,args.output)
