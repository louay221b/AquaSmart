"""Create SVG/PDF/PNG and a CSV from measured V10 JSON (never synthetic curves)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {'fedavg':'#2563EB', 'personalized_sgd':'#F28C28',
          'local_ridge_common':'#8B5CF6','local_mean':'#97CFA6'}
NAMES={'fedavg':'FedAvg','personalized_sgd':'Personalized FL',
       'local_ridge_common':'Local Ridge','local_mean':'Local Mean'}


def build(json_path, out_dir):
    d=json.loads(Path(json_path).read_text(encoding='utf-8'))
    if d.get('protocol')!='secfed-v10-scarcity-fixed-config-1':
        raise ValueError('Wrong experiment JSON')
    out_dir.mkdir(parents=True,exist_ok=True)
    table=d['summary']; caps=[x['cap'] for x in table]; ids=np.arange(len(caps))
    labels=[('All' if d['dataset']=='aquaculture' and c==3000 else str(c)) for c in caps]
    plt.rcParams.update({'font.family':'serif','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(11.5,4),constrained_layout=True)
    for ax,metric in zip(axs,('micro','macro')):
        for method,color in COLORS.items():
            vals=np.array([t['methods'][method][metric]['mean'] for t in table]);
            sd=np.array([t['methods'][method][metric]['sd'] for t in table]);
            ax.plot(ids,vals,'o-',color=color,lw=1.8,ms=5,label=NAMES[method]);
            ax.fill_between(ids,vals-sd,vals+sd,color=color,alpha=.10,lw=0)
        ax.set_xticks(ids,labels);ax.set_xlabel('Training observations per site (cap)');
        ax.set_ylabel('Test RMSE (log-transformed target)');ax.set_title(f'{metric.title()}-RMSE');
        ax.grid(axis='y',alpha=.2)
    axs[1].legend(fontsize=8,ncol=2,frameon=False)
    for ext in ('pdf','png'):
        fig.savefig(out_dir/f'scarcity_micro_macro.{ext}',bbox_inches='tight',dpi=230)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.8),constrained_layout=True)
    differences=[x['local_minus_personal_micro']['mean'] for x in table]
    ax.axhline(0,color='#777777',lw=1)
    ax.plot(ids,differences,'-o',color='#F28C28',lw=2)
    ax.fill_between(ids,0,differences,where=np.array(differences)>0,facecolor='#97CFA6',alpha=.25)
    ax.set_xticks(ids,labels);ax.set_xlabel('Training observations per site (cap)')
    ax.set_ylabel('Local Ridge RMSE − Personalized FL RMSE');
    ax.set_title('Positive values favor personalized federated learning')
    ax.grid(axis='y',alpha=.18)
    for ext in ('pdf','png'):
        fig.savefig(out_dir/f'scarcity_relative_gain.{ext}',bbox_inches='tight',dpi=230)
    plt.close(fig)
    with (out_dir/'scarcity_summary.csv').open('w',newline='',encoding='utf-8') as fh:
        writer=csv.writer(fh);writer.writerow(['dataset','cap','method','micro_mean','micro_sd','macro_mean','macro_sd'])
        for c in table:
            for method,metrics in c['methods'].items():
                writer.writerow([d['dataset'],c['cap'],method,metrics['micro']['mean'],
                                 metrics['micro']['sd'],metrics['macro']['mean'],metrics['macro']['sd']])
    return out_dir

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,default=Path('scarcity_figures'))
    args=ap.parse_args()
    print('Created figures:', build(args.results,args.output_dir))
