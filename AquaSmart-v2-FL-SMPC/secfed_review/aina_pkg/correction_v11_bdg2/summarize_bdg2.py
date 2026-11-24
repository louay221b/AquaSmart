"""Aggregate verified BDG2 independent-client runs; emit tables and vector plots."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from bdg2_settings import read_json

COLORS={'plain':'#2563EB','secure':'#F28C28','delta':'#8B5CF6','green':'#9AD69A'}

def summarize(directory,output):
    records=[]
    for seed in range(5):
        p=directory/f'bdg2_seed{seed}_verified.json'
        if not p.exists():raise FileNotFoundError(f'Missing verified run for seed {seed}: {p}')
        v=read_json(p)
        if v['seed']!=seed or v['sites']!=15:raise ValueError('Unexpected seed or site count')
        row={
            'seed':seed,'rounds':v['rounds'],
            'max_secure_sum_step_error_inf':v['max_secure_sum_step_error_inf'],
            'max_secure_vs_plain_trajectory_inf':v['max_secure_vs_plain_trajectory_inf'],
            'max_v6_reference_metric_error':v['max_plaintext_reference_metric_difference'],
            'application_frame_bytes_total':v['application_frame_bytes_total'],
            'mean_training_round_wall_ms':v['mean_training_round_wall_ms'],
            'p95_training_round_wall_ms':v['p95_training_round_wall_ms'],
        }
        for mode in ('global','personalized'):
            for path,kind in [('secure_metrics','secure'),('plaintext_metrics','plain')]:
                for metric in ('micro','macro','r2'):
                    row[f'{mode}_{kind}_{metric}']=v[path][mode][metric]
        records.append(row)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'v11_bdg2_per_seed.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    summary={'protocol':'secfed-v11-bdg2-independent-v1','n_seeds':5,'sites':15,
             'total_training_rounds':sum(x['rounds'] for x in records),
             'statistics':{k:{'mean':float(np.mean([r[k] for r in records])),
                              'std':float(np.std([r[k] for r in records],ddof=1)),
                              'min':float(min(r[k] for r in records)),
                              'max':float(max(r[k] for r in records))}
                            for k in records[0] if k not in ('seed','rounds')}}
    with (output/'v11_bdg2_summary.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'serif','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
        fig,axs=plt.subplots(1,3,figsize=(10.5,2.9),constrained_layout=True)
        xs=np.array([q['seed'] for q in records]);
        for mode,ls in [('global','-o'),('personalized','--s')]:
            for kind,c in [('plain',COLORS['plain']),('secure',COLORS['secure'])]:
                axs[0].plot(xs,[r[f'{mode}_{kind}_micro'] for r in records],ls,color=c,
                            label=f'{mode}: {kind}',lw=1.4,ms=4)
        axs[0].set_title('(a) Test micro-RMSE');axs[0].set_ylabel('RMSE (log1p kWh)')
        axs[0].legend(fontsize=6.5,ncol=2,loc='best')
        axs[1].semilogy(xs,[r['max_secure_vs_plain_trajectory_inf'] for r in records],'-o',
                        color=COLORS['delta'],ms=4)
        axs[1].set_title('(b) Trajectory numerical difference')
        axs[1].set_ylabel(r'Max $L_\infty$ gap')
        axs[2].bar(xs,[r['application_frame_bytes_total']/1e6 for r in records],color=COLORS['green'])
        axs[2].set_title('(c) Network app traffic')
        axs[2].set_ylabel('MB per run')
        for ax in axs:ax.set_xticks(xs);ax.set_xlabel('Seed');ax.grid(axis='y',alpha=.2)
        fig.savefig(output/'v11_bdg2_independent_clients.pdf',bbox_inches='tight',pad_inches=.12)
        fig.savefig(output/'v11_bdg2_independent_clients.png',bbox_inches='tight',dpi=300,pad_inches=.12)
        plt.close(fig)
    except ImportError:
        print('Matplotlib absent: CSV and JSON still created')
    print('Saved summary in',output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    summarize(args.results_dir,args.output_dir)

if __name__=='__main__':main()
