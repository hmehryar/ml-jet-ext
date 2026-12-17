"""Stage 2G: audited, deterministic publication-ready figures and tables."""
import argparse
import io
import json
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import independent_audit as audit
from .common import inside, sha, require, json_bytes
from .production_archive import publish, verify, csv_bytes

ORDER=['G0','G1a','factor_full_legacy','factor_range_full','factor_range_legacy','factor_spacing_full','factor_spacing_legacy','factor_legacy_full','G1b']
SHORT=['G0','G1a','F/L','R/F','R/L','S/F','S/L','L/F','G1b']
MAIN=['G0','G1a','G1b']
SEEDS=audit.SEEDS
COLORS=['#52657a','#d18b32','#167f84']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.grid':False,'legend.frameon':False})


def render(raw,audit_receipt,audit_sha):
    require(audit_receipt['status']=='PASS' and audit_receipt['production_manifest_sha256']==audit.PIN,'Independent audit required')
    summary={(r['condition'],r['metric']):(float(r['mean']),float(r['sample_sd'])) for r in audit.rows(raw['metrics/summary_mean_sd.csv'])}
    pairs={(r['contrast'],r['metric']):r for r in audit.rows(raw['paired_comparisons/seed_differences.csv'])}
    effects={(r['contrast'],r['metric']):r for r in audit.rows(raw['factorial/effects.csv'])}
    perseed={(int(r['seed']),r['condition'],r['metric']):float(r['value']) for r in audit.rows(raw['metrics/per_seed.csv'])}
    transitions={(int(r['seed']),r['condition'],r['head']):r for r in audit.rows(raw['paired_comparisons/transitions.csv'])}
    overlap=audit.rows(raw['metrics/source_overlap.csv']); conf=json.loads(raw['confusion_matrices/confusion.json'])
    output={}; caption=[]
    def values(c,m,scale=100):return np.array(summary[c,m])*scale
    def save(fig,stem,desc):
        for ext in ('pdf','png'):
            stream=io.BytesIO(); meta={'Creator':'ML-JET-Ext T06-02','CreationDate':datetime(2000,1,1,tzinfo=timezone.utc),'ModDate':datetime(2000,1,1,tzinfo=timezone.utc)} if ext=='pdf' else {'Software':'ML-JET-Ext T06-02'}
            fig.savefig(stream,format=ext,bbox_inches='tight',pad_inches=.04,metadata=meta,dpi=300)
            output[f'figures/{stem}.{ext}']=stream.getvalue()
        plt.close(fig);caption.append(f'- **{stem}:** {desc}')
    def grouped(metrics,labels,ylabel,stem,desc,conditions=MAIN,scale=100):
        fig,ax=plt.subplots(figsize=(6.4,3.1),layout='constrained'); x=np.arange(len(metrics)); w=.8/len(conditions)
        for i,c in enumerate(conditions):
            v=np.array([values(c,m,scale) for m in metrics]); ax.bar(x+(i-(len(conditions)-1)/2)*w,v[:,0],w,yerr=v[:,1],capsize=2,label=c,color=COLORS[i%3],edgecolor='white',linewidth=.4)
        ax.set_xticks(x,labels);ax.set_ylabel(ylabel); low=min(values(c,m,scale)[0]-values(c,m,scale)[1] for c in conditions for m in metrics);ax.set_ylim(bottom=min(0.,low*1.15));ax.legend(ncol=len(conditions),loc='upper center',bbox_to_anchor=(.5,1.15));ax.yaxis.grid(alpha=.18);ax.set_axisbelow(True);save(fig,stem,desc)
    fig,ax=plt.subplots(figsize=(4.5,3.1),layout='constrained'); x=np.arange(3)
    for i,c in enumerate(MAIN):
        m,sd=values(c,'joint_top1');ax.bar(i,m,yerr=sd,capsize=4,color=COLORS[i],width=.62);ax.text(i,m+sd+1,f'{m:.2f}',ha='center',fontsize=9)
    for j,s in enumerate(SEEDS):ax.scatter(x+(j-1)*.10,[100*perseed[s,c,'joint_top1'] for c in MAIN],color='black',s=12,zorder=5)
    ax.set_xticks(x,MAIN);ax.set_ylabel('Joint Top-1 accuracy (%)');ax.set_ylim(0,max(values(c,'joint_top1').sum() for c in MAIN)*1.27);save(fig,'F01_principal_comparison','Joint Top-1, three-seed mean ± sample SD; dots are individual seeds. G0 uses all validation identities; G1a and G1b use the same 480 retained identities.')
    grouped(['alpha_accuracy','q0_accuracy','joint_accuracy','alpha_macro_f1','q0_macro_f1','joint_macro_f1'],['α accuracy','Q₀ accuracy','Joint acc.','α macro F1','Q₀ macro F1','Joint F1'],'Metric (%)','F02_accuracy_f1','Accuracy and macro F1; retained-truth macro averaging on the legacy subset. Error bars: sample SD.')
    fig,ax=plt.subplots(figsize=(4.6,3.1),layout='constrained'); ar=['full','range','spacing','legacy']; qr=['full','legacy']; mat=np.array([[values(audit.name(a,q),'joint_top1')[0] for q in qr] for a in ar]);im=ax.imshow(mat,cmap='viridis',aspect='auto',vmin=0,vmax=max(35,mat.max()));
    for i,a in enumerate(ar):
        for j,q in enumerate(qr):
            m,sd=values(audit.name(a,q),'joint_top1');ax.text(j,i,f'{m:.2f} ± {sd:.2f}',ha='center',va='center',color='white' if m<.62*max(35,mat.max()) else 'black',fontsize=9)
    ax.set_xticks(range(2),['Full Q₀','Legacy Q₀']);ax.set_yticks(range(4),['Full α','Range α','Spacing α','Legacy α']);fig.colorbar(im,ax=ax,label='Joint Top-1 (%)');save(fig,'F03_factorial_heatmap','All eight candidate grids evaluated on the identical legacy subset; cells show mean ± sample SD.')
    grouped(['joint_top1','joint_top3','joint_top5','joint_physical_within1','joint_physical_within2'],['Top-1','Top-3','Top-5','Physical ±1','Physical ±2'],'Joint accuracy (%)','F04_topk_tolerance','Physical ±1 = (0.05, 0.5); physical ±2 = (0.10, 1.0) for (α, Q₀), respectively. These fixed physical tolerances are distinct from active-grid class steps.')
    grouped(['alpha_normalized_mae_physical','alpha_normalized_rmse_physical','q0_normalized_mae_physical','q0_normalized_rmse_physical'],['α MAE','α RMSE','Q₀ MAE','Q₀ RMSE'],'Normalized error (%)','F05_physical_errors','Physical MAE/RMSE divided by fixed historical ranges 0.3 and 2.0. Raw physical values are in the CSV tables.')
    for head in ('alpha','q0','joint'):
        fig,axs=plt.subplots(1,2,figsize=(8.0,3.8) if head=='joint' else (6.8,3.0),layout='constrained');
        for ax,c in zip(axs,['G1a','G1b']):
            v=conf[f'{SEEDS[0]}/{c}']['views'][head]; counts=np.sum([conf[f'{s}/{c}']['views'][head]['collapsed'] for s in SEEDS],axis=0); matrix=counts/counts.sum(axis=1,keepdims=True); im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues',aspect='auto'); ax.set_title(c);ax.set_xlabel('Predicted');ax.set_ylabel('True'); truth=v['truth_indices']; labs=[str(i) for i in truth]; ax.set_xticks(range(len(labs)+1),labs+['Out'],rotation=90 if head=='joint' else 0);ax.set_yticks(range(len(labs)),labs)
        fig.colorbar(im,ax=axs,label='Row-normalized frequency',shrink=.85);save(fig,'F06_confusion_'+head,'Pooled seed confusion counts, row-normalized for display; indices are global classes (joint = α-index × 5 + Q₀-index). Out retains predictions outside legacy truth space; repeated seeds are not independent samples.')
    fig,axs=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained');conds=ORDER[2:]; labels=SHORT[2:]; xs=np.arange(len(conds)); recovered=np.array([[int(transitions[s,c,'joint']['incorrect_to_correct']) for s in SEEDS] for c in conds]);axs[0].bar(xs,recovered.mean(1),yerr=recovered.std(1,ddof=1),capsize=2,color=COLORS[2]);axs[0].set_ylabel('Recovered classifications / 480');v=np.array([values(c,'joint_excluded_probability_mass') for c in conds]);axs[1].bar(xs,v[:,0],yerr=v[:,1],capsize=2,color=COLORS[1]);axs[1].set_ylabel('Excluded joint mass (%)');
    for ax in axs:ax.set_xticks(xs,labels,rotation=45);ax.set_ylim(bottom=0)
    save(fig,'F07_recovery_mass','Incorrect-to-correct transitions relative to G1a and excluded probability mass of the full factorized distribution. Mean ± sample SD. F, R, S, L denote full, range-reduced, spacing-reduced and legacy α grids; F/L after the slash denotes the Q₀ grid.')
    fig,ax=plt.subplots(figsize=(5.5,3.1),layout='constrained');xs=np.arange(2)
    for j,g in enumerate(['no_detected_overlap','affected']):
        v=np.array([[float(r['joint_accuracy']) for r in overlap if r['condition']==c and r['group']==g] for c in ['G1a','G1b']])*100;ax.bar(xs+(j-.5)*.35,v.mean(1),.35,yerr=v.std(1,ddof=1),capsize=3,color=COLORS[j],label='No detected overlap' if j==0 else 'Affected')
    ax.set_xticks(xs,['G1a','G1b']);ax.set_ylabel('Joint accuracy (%)');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2);ax.set_ylim(bottom=0);save(fig,'F08_source_overlap','Descriptive strata, 240 legacy aggregates each in production. Strata differ by configuration; not a causal leakage estimate.')
    grouped(['joint_top1','joint_top1_chance','joint_top1_chance_adjusted'],['Raw','Uniform chance','Chance-adjusted'],'Accuracy (%)','F09_chance_adjustment','Chance adjustment uses (A − 1/C)/(1 − 1/C). It does not eliminate all class-count or task-difficulty differences.')
    fig,ax=plt.subplots(figsize=(5.2,3.0),layout='constrained');x=np.arange(3)
    for j,(l,r) in enumerate([('G1a','G0'),('G1b','G1a')]):
        y=np.array([100*(perseed[s,l,'joint_top1']-perseed[s,r,'joint_top1']) for s in SEEDS]);ax.plot(x,y,'o-',label=f'{l} − {r}',color=COLORS[j+1]);
    ax.axhline(0,color='0.4',lw=.7);ax.set_xticks(x,[str(s) for s in SEEDS]);ax.set_xlabel('Seed');ax.set_ylabel('Paired difference (pp)');ax.legend();save(fig,'F10_paired_seed_differences','Seed-paired differences; G1a−G0 measures composition, G1b−G1a measures candidate restriction on identical samples.')
    # Full published tables are preserved as exact CSV copies, not rounded plots.
    for k in ('metrics/per_seed.csv','metrics/per_class.csv','metrics/summary_mean_sd.csv','metrics/source_overlap.csv','paired_comparisons/seed_differences.csv','paired_comparisons/transitions.csv','factorial/effects.csv'):
        output['tables/'+k.rsplit('/',1)[1]]=raw[k]
    keys=['alpha_accuracy','q0_accuracy','joint_top1','joint_top3','joint_top5','joint_macro_f1']
    def latex_table(headers,data):
        return ('\\begin{tabular}{l'+'r'*(len(headers)-1)+'}\n\\toprule\n'+' & '.join(headers)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(r)+r' \\' for r in data)+'\n\\bottomrule\n\\end{tabular}\n').encode()
    def ms(c,k,scale=100):
        m,sd=values(c,k,scale);return f'${m:.2f} \\pm {sd:.2f}$'
    output['tables/principal.tex']=latex_table(['Condition',r'$\alpha_s$',r'$Q_0$','Top-1','Top-3','Top-5','Macro F1'],[[s]+[ms(c,k) for k in keys] for c,s in zip(ORDER,SHORT)])
    output['tables/factorial.tex']=latex_table(['Alpha grid','Full $Q_0$','Legacy $Q_0$'],[[a.title(),ms(audit.name(a,'full'),'joint_top1'),ms(audit.name(a,'legacy'),'joint_top1')] for a in ['full','range','spacing','legacy']])
    output['tables/physical_errors.tex']=latex_table(['Condition',r'$\alpha_s$ MAE',r'$\alpha_s$ RMSE',r'$Q_0$ MAE',r'$Q_0$ RMSE'],[[c]+[f'${summary[c,k][0]:.4f} \\pm {summary[c,k][1]:.4f}$' for k in ['alpha_mae_physical','alpha_rmse_physical','q0_mae_physical','q0_rmse_physical']] for c in MAIN])
    output['tables/chance.tex']=latex_table(['Condition','Raw','Uniform chance','Adjusted'],[[c]+[ms(c,k) for k in ['joint_top1','joint_top1_chance','joint_top1_chance_adjusted']] for c in MAIN])
    output['tables/paired.tex']=latex_table(['Contrast','Mean (pp)','SD (pp)'],[[label.replace('_',r'\_'),f'{100*float(pairs[label,"joint_top1"]["mean"]):+.2f}',f'{100*float(pairs[label,"joint_top1"]["sample_sd"]):.2f}'] for label in ['G1a-G0','G1b-G1a']])
    def delta(k):
        r=pairs[k,'joint_top1'];return f'{100*float(r["mean"]):+.4f} ± {100*float(r["sample_sd"]):.4f} pp'
    def fmt(c,k):
        m,sd=values(c,k);return f'{m:.2f} ± {sd:.2f}%'
    inter=effects['alpha_legacy_q_range_interaction','joint_top1']; adj=100*(summary['G1b','joint_top1_chance_adjusted'][0]-summary['G1a','joint_top1_chance_adjusted'][0])
    # Report full factorial comparisons and descriptive diagnostics from audited values.
    detail='## Factorial candidate-grid analysis\n\n| Alpha grid | Full Q0 | Legacy Q0 | Q0 restriction effect (pp) |\n|---|---:|---:|---:|\n'
    for a in ('full','range','spacing','legacy'):
        er=effects['q_range_at_alpha_'+a,'joint_top1']
        detail+=f"| {a} | {fmt(audit.name(a,'full'),'joint_top1')} | {fmt(audit.name(a,'legacy'),'joint_top1')} | {100*float(er['mean']):+.2f} ± {100*float(er['sample_sd']):.2f} |\n"
    detail+='\n## Marginal, physical and probabilistic metrics\n\n| Metric | G1a | G1b | Paired difference (pp) |\n|---|---:|---:|---:|\n'
    for k in ('alpha_accuracy','q0_accuracy','alpha_macro_f1','q0_macro_f1','joint_macro_f1','joint_top3','joint_top5','joint_physical_within1','joint_physical_within2','joint_top1_chance_adjusted'):
        r=pairs['G1b-G1a',k];detail+=f"| {k} | {fmt('G1a',k)} | {fmt('G1b',k)} | {100*float(r['mean']):+.2f} ± {100*float(r['sample_sd']):.2f} |\n"
    detail+='\n| Physical or probabilistic metric | G1a | G1b |\n|---|---:|---:|\n'
    for k in ('alpha_mae_physical','alpha_rmse_physical','q0_mae_physical','q0_rmse_physical','joint_nll','joint_excluded_probability_mass'):
        detail+='| '+k+' | '+' | '.join(f'{summary[c,k][0]:.5f} ± {summary[c,k][1]:.5f}' for c in ('G1a','G1b'))+' |\n'
    detail+='\n## Recovered predictions and source-overlap stratification\n\n| Seed | G1a correct | G1b correct | Incorrect to correct | Correct to incorrect |\n|---:|---:|---:|---:|---:|\n'
    for s in SEEDS:
        t=transitions[s,'G1b','joint'];cc=int(t['correct_to_correct']);ic=int(t['incorrect_to_correct']);ci=int(t['correct_to_incorrect']);detail+=f'| {s} | {cc+ci} | {cc+ic} | {ic} | {ci} |\n'
    detail+='\n| Source stratum | G1a joint accuracy | G1b joint accuracy |\n|---|---:|---:|\n'
    for group in ('no_detected_overlap','affected'):
        cells=[]
        for c in ('G1a','G1b'):
            v=np.array([float(r['joint_accuracy']) for r in overlap if r['condition']==c and r['group']==group]);cells.append(f'{100*v.mean():.2f} ± {100*v.std(ddof=1):.2f}%')
        detail+='| '+group+' | '+' | '.join(cells)+' |\n'
    detail+='\nBoth strata contain the same identities across conditions. The difference between strata cannot establish a causal source-overlap effect because the overlap groups differ in physical configuration.\n'
    report=f'''# T06-02 — Legacy parameter-space restricted inference\n\nIndependent audit: PASS. Production manifest SHA-256: `{audit.PIN}`. Audit manifest SHA-256: `{audit_sha}`.\n\n## Principal findings\n\n| Condition | Joint Top-1 | Joint Top-3 | Joint Top-5 | Macro F1 |\n|---|---:|---:|---:|---:|\n'''+''.join(f'| {c} | '+ ' | '.join(fmt(c,k) for k in ['joint_top1','joint_top3','joint_top5','joint_macro_f1'])+' |\n' for c in MAIN)+f'''\nG1a−G0: {delta('G1a-G0')}. G1b−G1a: {delta('G1b-G1a')}. The latter compares the same validation identities and the same cached historical logits; only the allowed candidate classes change. Restriction uses prior knowledge that every ground-truth parameter lies in the retained grid. This does not demonstrate improvement for arbitrary full-space inputs.\n\nThe complete α restriction × Q₀ range interaction is {100*float(inter['mean']):+.4f} ± {100*float(inter['sample_sd']):.4f} pp. Uniform-chance-adjusted joint Top-1 changes by {adj:+.4f} pp from G1a to G1b. Alpha spacing and range contrasts retain different class counts; their effects are not isolated from candidate count. Full factorial effects and seed values are in tables/effects.csv.\n\n{detail}\n\n## Interpretation and limits\n\n- Three seeds, means and sample SD (not confidence intervals). No hypothesis tests or independent-sample claims.\n- Macro F1 averages retained truth labels on the legacy subset; excluded predictions count as errors. G0 and G1 comparisons have different truth support.\n- Fixed physical tolerances are comparable; active-grid class-step tolerances are not equivalent across different grids. Top-k metrics depend on candidate count.\n- The dataset is aggregate-disjoint, not source-disjoint. In the production subset 240/480 validation aggregates have detected within-configuration source overlap; 8,615/240,000 source occurrences are shared. Stratified results are descriptive and confounded by configuration.\n- G2 retraining has not been performed. No held-out test access, model training, or checkpoint deserialization. The historical JetBench result is not a controlled comparison and is not included in the audited plots.\n\n## Table and figure conventions\n\nLaTeX fragments require booktabs. LaTeX accuracy and F1 values are percentages; CSV fractions retain the production metric scale. Physical error tables retain physical units. F, R, S, L denote full, range-reduced, spacing-reduced and legacy alpha grids; the second letter denotes the full or legacy Q0 grid. G0 uses all validation identities.\n\n## Figure captions\n\n'''+ '\n'.join(caption)+'\n'
    output['reports/scientific_report.md']=report.encode('utf8')
    output['reports/report_receipt.json']=json_bytes(dict(status='PASS',production_manifest_sha256=audit.PIN,audit_manifest_sha256=audit_sha,matplotlib_version=matplotlib.__version__,numpy_version=np.__version__,figure_pairs=len(caption),held_out_accessed=False,production_training_performed=False))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--apply',action='store_true');g.add_argument('--verify',action='store_true');p.add_argument('--authorization',required=True);args=p.parse_args()
    require(args.authorization==audit.TOKEN,'Explicit Stage 2FG authorization required')
    # Reconstruct independent audit and verify its immutable bytes before plotting.
    root,expected,raw=audit.build();ap=inside(root,audit.AUDIT);verify(ap,expected); ah=sha(ap/'SHA256SUMS')
    result=render(raw,json.loads(expected['audit_receipt.json']),ah)
    audit.read_archive(inside(root,audit.PROD),audit.PIN,audit.FILES);verify(ap,expected)
    require(audit.source_guard()==json.loads(expected['audit_receipt.json'])['source_sha256'],'Reporting source changed')
    out=inside(root,audit.REPORT);status=publish(out,result) if args.apply else 'VERIFIED';count=verify(out,result)
    print(json.dumps(dict(status=status,files_verified=count,output=str(out),checksum_manifest_sha256=sha(out/'SHA256SUMS'),audit_manifest_sha256=ah),indent=2,sort_keys=True))

if __name__=='__main__':main()
