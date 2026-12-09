"""Render complete measured NLL/PPL sweeps; refuse to fill in missing inference."""
import argparse,csv,json,os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/smollm-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,default=Path('runs/base-offline-100m-1ep-v1/activation-sigma-sweep'))
a=p.parse_args();OUT=a.input/'figures'
status=json.loads((a.input/'status.json').read_text())
if not status['complete']:raise RuntimeError(f"{status['missing_seed_rows']} per-seed results missing. Run the GPU evaluation before plotting.")
with (a.input/'summary.csv').open() as f:rows=list(csv.DictReader(f))
teacher=json.loads((a.input/'teacher.json').read_text())
MODES=['ideal','analog_curve','analog_full','noise_only'];SIGMAS=[.01,.1,.5,1.]
COLORS=['#4477AA','#228833','#CCBB44','#AA3377']
LABELS=['A: Exact SiLU','B: Analog curve','C: Curve + noise','D: Exact + noise']
assert len(rows)==256
index={(r['train_mode'],r['split'],r['eval_mode'],r['weight_noise'],float(r['activation_sigma'])):r for r in rows}
assert len(index)==256 and all(int(r['seeds'])==10 for r in rows)
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':10,
 'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'none',
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
for split in ['wikitext','fineweb']:
 for metric,label in [('nll','NLL'),('perplexity','PPL')]:
  fig,axes=plt.subplots(2,4,figsize=(14,8))
  fig.subplots_adjust(left=.065,right=.985,bottom=.17,top=.76,wspace=.3,hspace=.44)
  display='WikiText-2 test' if split=='wikitext' else 'FineWeb validation'
  fig.suptitle(f'{display}: trained-model robustness to activation noise',fontsize=15,fontweight='bold',y=.98)
  fig.text(.5,.93,f'{label}: lower is better | frozen last checkpoints | mean ± sample SD, 10 paired hardware seeds',ha='center')
  fig.legend(handles=[Line2D([0],[0],color=c,marker='o',label=l) for c,l in zip(COLORS,LABELS)],loc='upper center',bbox_to_anchor=(.5,.90),ncol=4)
  for i,weight in enumerate(['gaussian','pcm']):
   for j,deploy in enumerate(MODES):
    ax=axes[i,j];bad=[]
    for mode,color in zip(MODES,COLORS):
     records=[index[mode,split,deploy,weight,s] for s in SIGMAS]
     mean=np.array([float(r[metric+'_mean']) if r[metric+'_mean'] else np.nan for r in records])
     sd=np.array([float(r[metric+'_std']) if r[metric+'_std'] else np.nan for r in records])
     for sigma,m in zip(SIGMAS,mean):
      if not np.isfinite(m):bad.append(f'{"ABCD"[MODES.index(mode)]}@{sigma:g}')
     if metric=='perplexity':assert np.all(mean[np.isfinite(mean)]>0)
     ax.errorbar(SIGMAS,mean,yerr=sd,color=color,marker='o',markersize=4,lw=1.4,capsize=2)
    ax.axhline(teacher[split][metric],color='#555555',ls='--',lw=.8)
    ax.set_xscale('log');ax.set_xticks(SIGMAS,labels=['0.01','0.1','0.5','1.0']);ax.set_xlim(.007,1.4)
    if metric=='perplexity':ax.set_yscale('log')
    ax.set_title(('No extra weight noise' if weight=='gaussian' else 'PCM weight noise')+f'\nDeploy {"ABCD"[j]}')
    ax.set_xlabel('Activation σ (log scale)');ax.set_ylabel(label+(' (log scale)' if metric=='perplexity' else ''))
    ax.grid(alpha=.15);ax.set_axisbelow(True)
    if bad:ax.text(.03,.97,'Nonfinite: '+', '.join(bad),transform=ax.transAxes,va='top',fontsize=8,color='#AA3377')
   # Shared y-limits across deployment panels in each weight-noise row.
   lows,highs=zip(*(ax.get_ylim() for ax in axes[i]));bounds=(min(lows),max(highs))
   for ax in axes[i]:ax.set_ylim(bounds)
  fig.text(.5,.09,'A/B deployment ignores activation σ: horizontal lines reuse existing evaluations. Only C/D require new inference.',ha='center',fontsize=9)
  fig.text(.5,.06,'C static gain SD = 0.01 and offset SD = 0.005 stay fixed. Dashed: digital teacher. No retraining or recalibration.',ha='center',fontsize=9)
  fig.text(.5,.03,'Nonfinite values are labelled, not imputed. On the log PPL axis, any nonpositive error-bar portion is outside the displayed domain.',ha='center',fontsize=8)
  name=f'{split}_{label.lower()}_sigma_sweep'
  fig.canvas.draw();require_matplotlib_panel_alignment(fig,json_out=OUT/f'{name}.alignment.json',strict=True)
  fig.savefig(OUT/f'{name}.png',dpi=300,facecolor='white');fig.savefig(OUT/f'{name}.pdf',facecolor='white');fig.savefig(OUT/f'{name}.svg',facecolor='white')
  plt.close(fig)
print(f'Figures saved to {OUT}')
