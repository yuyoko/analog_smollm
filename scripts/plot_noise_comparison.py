"""Plot existing offline KD results only; no model loading or inference."""
import csv,hashlib,json,os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/smollm-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT=Path('runs/base-offline-100m-1ep-v1')
DATA=ROOT/'cross-eval'
OUT=Path('artifacts/noise-comparison');OUT.mkdir(parents=True,exist_ok=True)
MODES=['ideal','analog_curve','analog_full','noise_only']
NAMES=['A: Exact SiLU','B: Analog curve','C: Curve + noise','D: Exact + noise']
COLORS=['#4477AA','#228833','#CCBB44','#AA3377']
WEIGHTS=['gaussian','pcm']
TITLES=['No extra weight noise','PCM programming noise']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':10,'axes.titlesize':11,
 'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
 'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.8,'legend.frameon':False,'savefig.dpi':300})
base=json.loads((DATA/'baseline.json').read_text())
observations=[];scores={};source_hashes={}
for mode in ['before',*MODES]:
 for kind in (['initial'] if mode=='before' else ['last','best']):
  for split in ['wikitext','fineweb']:
   for deploy in MODES:
    for noise in WEIGHTS:
     path=DATA/('before' if mode=='before' else f'{mode}/{kind}')/f'{split}-{deploy}-{noise}.json'
     raw=path.read_bytes();source_hashes[str(path)]=hashlib.sha256(raw).hexdigest()
     item=json.loads(raw);rows=item['rows'];ident=item['identity']
     assert [r['seed'] for r in rows]==list(range(10))
     assert ident['eval_mode']==deploy and ident['weight_noise']==noise and ident['split']==split
     for metric in ['nll','perplexity']:
      values=np.array([r[metric] for r in rows]);assert np.isfinite(values).all()
      scores[mode,kind,split,deploy,noise,metric]=values
     for row in rows:
      observations.append(dict(train_mode=mode,checkpoint=kind,split=split,eval_mode=deploy,weight_noise=noise,
          seed=row['seed'],nll=row['nll'],perplexity=row['perplexity'],tokens=row['tokens']))
for mode in MODES:
 assert json.loads((ROOT/mode/'best_model.json').read_text())['step']==24576
 for key in list(scores):
  if key[:2]==(mode,'last'):
   assert np.array_equal(scores[key],scores[(mode,'best',*key[2:])])
for split,t in base['teacher'].items():
 observations.append(dict(train_mode='teacher',checkpoint='digital',split=split,eval_mode='digital',weight_noise='none',seed='',**t))
with (OUT/'source_data.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(observations[0]));writer.writeheader();writer.writerows(observations)
(OUT/'source_sha256.json').write_text(json.dumps(source_hashes,indent=2))

def vals(mode,split,deploy,noise,metric='perplexity'):
 return scores[mode,'initial' if mode=='before' else 'last',split,deploy,noise,metric]

def export(fig,name):
 fig.canvas.draw()
 require_matplotlib_panel_alignment(fig,json_out=OUT/f'{name}.alignment.json',strict=True)
 fig.savefig(OUT/f'{name}.png',dpi=300,facecolor='white')
 fig.savefig(OUT/f'{name}.pdf',facecolor='white')
 fig.savefig(OUT/f'{name}.svg',facecolor='white')
 plt.close(fig)

def header(fig,title,subtitle,legend=True):
 fig.suptitle(title,y=.98,fontsize=15,fontweight='bold')
 fig.text(.5,.925,subtitle,ha='center',fontsize=10)
 if legend:
  handles=[Line2D([0],[0],color=c,lw=4,label=n) for c,n in zip(COLORS,NAMES)]
  fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.89),ncol=4)

def grouped(split,metric):
 display='WikiText-2 test' if split=='wikitext' else 'FineWeb validation'
 label='PPL' if metric=='perplexity' else 'NLL'
 fig,axes=plt.subplots(1,2,figsize=(12,5.5))
 fig.subplots_adjust(left=.075,right=.98,bottom=.20,top=.74,wspace=.22)
 header(fig,f'{display}: transfer across deployment conditions',f'{label}: lower is better | last = best | mean ± sample SD, 10 hardware seeds')
 ceiling=max(vals(m,split,d,n,metric).max() for m in MODES for d in MODES for n in WEIGHTS)*1.13
 teacher=base['teacher'][split][metric]
 for ax,noise,title in zip(axes,WEIGHTS,TITLES):
  for j,(mode,color) in enumerate(zip(MODES,COLORS)):
   values=[vals(mode,split,d,noise,metric) for d in MODES]
   ax.bar(np.arange(4)+(j-1.5)*.19,[v.mean() for v in values],width=.18,
          yerr=[v.std(ddof=1) for v in values],color=color,capsize=2,error_kw={'elinewidth':.8})
  ax.axhline(teacher,color='#555555',ls='--',lw=1)
  ax.set(title=title,xticks=range(4),xticklabels=['A','B','C','D'],xlabel='Deployed SiLU condition',ylim=(0,ceiling),ylabel=label)
  ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
 fig.text(.5,.065,f'Dashed line: digital teacher {label} = {teacher:.3f}. Colors identify the training condition.',ha='center',fontsize=9)
 fig.text(.5,.025,'All students retain analog linear layers. “No extra weight noise” retains the selected activation errors.',ha='center',fontsize=9)
 export(fig,f'{split}_{label.lower()}_comparison')

def baseline(split):
 display='WikiText-2 test' if split=='wikitext' else 'FineWeb validation'
 fig,axes=plt.subplots(1,2,figsize=(12,5.4))
 fig.subplots_adjust(left=.075,right=.98,bottom=.18,top=.72,wspace=.22)
 header(fig,f'{display}: adaptation restores analog performance','Each model evaluated in its native SiLU condition | mean ± SD, 10 hardware seeds',False)
 fig.legend(handles=[Line2D([0],[0],color='#BBBBBB',lw=6,label='Before KD'),Line2D([0],[0],color='#4477AA',lw=6,label='After KD'),Line2D([0],[0],color='#555555',ls='--',label='Digital teacher')],loc='upper center',bbox_to_anchor=(.5,.88),ncol=3)
 for ax,noise,title in zip(axes,WEIGHTS,TITLES):
  pre=[vals('before',split,m,noise) for m in MODES];post=[vals(m,split,m,noise) for m in MODES]
  for shift,arrays,color in [(-.18,pre,'#BBBBBB'),(.18,post,'#4477AA')]:
   ax.bar(np.arange(4)+shift,[v.mean() for v in arrays],width=.33,color=color,
          yerr=[v.std(ddof=1) for v in arrays],capsize=3,error_kw={'elinewidth':1})
   for i,v in enumerate(arrays):ax.text(i+shift,(v.mean()+v.std(ddof=1))*1.13,f'{v.mean():.1f}',ha='center',fontsize=9)
  ax.axhline(base['teacher'][split]['perplexity'],ls='--',color='#555555',lw=1)
  assert all(np.all(v > 0) for v in pre+post)
  ax.set_yscale('log');ax.set(ylim=(10,850),title=title,ylabel='PPL (log scale)',xticks=range(4),xticklabels=['A','B','C','D'],xlabel='Training = deployment condition')
  ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
 fig.text(.5,.045,'A: Exact SiLU    B: Analog curve    C: Curve + noise    D: Exact + noise. Lower PPL is better.',ha='center',fontsize=9)
 export(fig,f'{split}_before_after')

def histogram(split):
 display='WikiText-2 test' if split=='wikitext' else 'FineWeb validation'
 fig,axes=plt.subplots(2,4,figsize=(14,7))
 fig.subplots_adjust(left=.055,right=.985,bottom=.14,top=.76,hspace=.53,wspace=.26)
 header(fig,f'{display}: PPL distributions after KD','10 paired hardware seeds per curve | identical bins within each row | last = best')
 for row,(noise,title) in enumerate(zip(WEIGHTS,TITLES)):
  allvalues=np.concatenate([vals(m,split,d,noise) for m in MODES for d in MODES])
  low,high=allvalues.min(),allvalues.max();pad=(high-low)*.08
  bins=np.linspace(low-pad,high+pad,9)
  for col,deploy in enumerate(MODES):
   ax=axes[row,col]
   for mode,color,style in zip(MODES,COLORS,['-','--',':','-.']):
    ax.hist(vals(mode,split,deploy,noise),bins=bins,histtype='step',color=color,lw=1.7,ls=style)
   ax.set(title=f'{title}\nDeploy {"ABCD"[col]}',xlabel='PPL',ylabel='Seed count' if col==0 else '',ylim=(0,11),yticks=[0,5,10],xlim=(bins[0],bins[-1]))
   ax.locator_params(axis='x',nbins=4)
 fig.text(.5,.05,'Hardware-seed spread, not training-seed uncertainty. Deterministic conditions can place all 10 seeds in one bin.',ha='center',fontsize=9)
 export(fig,f'{split}_ppl_histogram')

for split in ['wikitext','fineweb']:
 grouped(split,'perplexity');grouped(split,'nll');baseline(split);histogram(split)
print(f'Exported 8 figures (PNG/PDF/SVG), {len(observations)} raw metric rows, alignment audits and source hashes to {OUT}')
