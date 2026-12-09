"""Render sampled AnalogSiLU responses; no neural model inference."""
import argparse,csv,json,os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/smollm-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,default=Path('artifacts/silu-noise-curves'))
OUT=parser.parse_args().input
meta=json.loads((OUT/'manifest.json').read_text());data=np.load(OUT/'curve_samples.npz')
MODES=['analog_curve','analog_full','noise_only']
LABELS=['B: Analog curve','C: Curve + mismatch + noise','D: Exact SiLU + noise']
COLORS=['#4477AA','#228833','#AA3377']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
 'font.size':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,
 'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
 'legend.frameon':False,'savefig.dpi':300})
rows=[]
for layer,view in [(0,'full'),(15,'full'),(29,'full'),(15,'zoom')]:
 name=f'layer{layer}_{view}';x=data[name+'_x'];ideal=data[name+'_ideal'];scale=meta['layers'][str(layer)]
 fig,axes=plt.subplots(3,4,figsize=(14,10))
 fig.subplots_adjust(left=.085,right=.985,top=.79,bottom=.12,wspace=.24,hspace=.35)
 fig.suptitle(f'SiLU activation curves: layer {layer} (zero-based)'+(' — local zoom' if view=='zoom' else ''),fontsize=16,fontweight='bold',y=.975)
 fig.text(.5,.935,f'Actual saved calibration: input scale = {scale["input_scale"]:.3f}, output RMS = {scale["output_scale"]:.3f} | 16 segments | B/C output limit = ±8 RMS',ha='center',fontsize=10)
 fig.text(.5,.905,'Only dynamic activation noise σ is varied. C retains gain SD = 0.01 and offset SD = 0.005 at every σ.',ha='center',fontsize=10)
 fig.legend(handles=[Line2D([0],[0],color='#333333',ls='--',lw=1.5,label='Exact SiLU'),Line2D([0],[0],color='#4477AA',lw=2,label='Mean response'),
                     Patch(facecolor='#4477AA',alpha=.22,label='Pointwise ±1 SD'),Line2D([0],[0],color='#4477AA',lw=.7,alpha=.55,label='One noisy forward (seed 0)')],
            loc='upper center',bbox_to_anchor=(.5,.88),ncol=4,fontsize=10)
 lows=[float(ideal.min())];highs=[float(ideal.max())]
 for mode in MODES:
  for j,_ in enumerate(meta['noise_values']):
   k=f'{name}_{mode}_{j}';lows.extend([float((data[k+'_mean']-data[k+'_sd']).min()),float(data[k+'_trace'].min())]);highs.extend([float((data[k+'_mean']+data[k+'_sd']).max()),float(data[k+'_trace'].max())])
 lo,hi=min(lows),max(highs);pad=(hi-lo)*.06
 for i,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS)):
  for j,sigma in enumerate(meta['noise_values']):
   ax=axes[i,j];k=f'{name}_{mode}_{j}';mean=data[k+'_mean'];sd=data[k+'_sd'];trace=data[k+'_trace']
   ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.22,linewidth=0)
   ax.plot(x,trace,color=color,alpha=.50,lw=.55)
   ax.plot(x,mean,color=color,lw=1.7)
   ax.plot(x,ideal,color='#333333',ls='--',lw=1.15)
   ax.set(xlim=(x[0],x[-1]),ylim=(lo-pad,hi+pad))
   ax.grid(alpha=.12);ax.set_axisbelow(True)
   if i==0:ax.set_title(f'σ = {sigma:g}'+(' (training setting)' if sigma==.01 else ''),pad=10)
   if j==0:ax.set_ylabel(label+'\nActivation output y',fontsize=10)
   if i==2:ax.set_xlabel('Activation input x')
   ax.locator_params(axis='x',nbins=4);ax.locator_params(axis='y',nbins=4)
   for n in range(len(x)):
    rows.append(dict(layer=layer,view=view,mode=mode,sigma=sigma,x=float(x[n]),ideal=float(ideal[n]),mean=float(mean[n]),sd=float(sd[n]),seed0_trace=float(trace[n])))
 fig.text(.5,.065,'B ignores σ: all four B curves are identical. C at σ = 0 still has static device mismatch; D at σ = 0 equals exact SiLU.',ha='center',fontsize=10)
 fig.text(.5,.035,'Mean and SD: 10 device seeds × 128 draws per device. Noise amplitude = σ × output RMS; these are behavioral simulations.',ha='center',fontsize=9)
 fig.canvas.draw()
 require_matplotlib_panel_alignment(fig,json_out=OUT/f'{name}.alignment.json',strict=True)
 fig.savefig(OUT/f'{name}.png',dpi=300,facecolor='white')
 fig.savefig(OUT/f'{name}.pdf',facecolor='white')
 fig.savefig(OUT/f'{name}.svg',facecolor='white')
 plt.close(fig)
with (OUT/'curve_data.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Exported four curve figures and full plotted source data.')
