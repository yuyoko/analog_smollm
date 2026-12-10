"""Render report figures at 90 mm; all labels >=8 pt."""
from pathlib import Path
import json,re,csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
root=Path(__file__).resolve().parents[1]
out=root/'report_figures'
out.mkdir(exist_ok=True)
W=90/25.4
plt.rcParams.update({'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 for t in fig.findobj(Text):
  if t.get_text():assert t.get_fontsize()>=8
 for ext in ['pdf','png']:fig.savefig(out/f'{name}.{ext}',dpi=220)
 plt.close(fig)
old=root/'runs/base-offline-100m-1ep-v1';new=root/'runs/base-offline-100m-activation-extension-v1'
names=['analog_full','analog_full-s0.1','analog_full-s1','narrow-full-s0.01','narrow-full-s0.1','narrow-full-s1']
labels=['Wider, σ=.01','Wider, σ=.1','Wider, σ=1','Narrow, σ=.01','Narrow, σ=.1','Narrow, σ=1']
colors=['#0072B2','#D55E00','#009E73']
metrics={}
for name in names:
 p=next(d/name/'metrics.json' for d in [old,new] if (d/name/'metrics.json').exists())
 metrics[name]=json.loads(p.read_text())
def rates(name,field,key):
 return 100*np.array([[r['activation_stats'][str(i)][key] for i in range(30)] for r in metrics[name][field]])
# Compare both calibrated ranges with identical measurement definitions.
for range_name,selected,filename in [('Narrow',names[3:],'layer_depth_saturation'),('Wider',names[:3],'layer_depth_saturation_wider')]:
 fig,axes=plt.subplots(2,1,figsize=(W,4.4),layout='constrained')
 for ax,key,title in zip(axes,['input_saturation_fraction','output_bound_fraction'],
                         ['Inputs outside calibrated range','Outputs reaching either bound']):
  for j,(field,late,color,hatch,label) in enumerate([
      ('student_before',False,'#9ecae1','', 'Before · layers 0–9'),
      ('student_before',True,'#2171b5','', 'Before · layers 20–29'),
      ('student_analog',False,'#fdd0a2','//', 'After · layers 0–9'),
      ('student_analog',True,'#d95f0e','//', 'After · layers 20–29')]):
   means=[];sds=[]
   for name in selected:
    values=rates(name,field,key)[:,20:30] if late else rates(name,field,key)[:,:10]
    per_seed=values.mean(axis=1)
    means.append(per_seed.mean());sds.append(per_seed.std(ddof=1))
   ax.bar(np.arange(3)+(j-1.5)*.20,means,.19,yerr=sds,capsize=2,
          color=color,hatch=hatch,edgecolor='white',linewidth=.3,label=label)
  ax.set(title=title,ylabel='Activation elements (%)',xticks=range(3),xticklabels=['0.01','0.1','1.0'])
  ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 axes[1].set_xlabel('Activation noise σ · '+range_name)
 fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=1,frameon=False)
 save(fig,filename)
# before-after scatter
fig,ax=plt.subplots(figsize=(W,3.5),layout='constrained')
for i in [0,2,3,5]:
 name=names[i];color=['#0072B2','#003f5c','#e1812c','#8f2d56'][[0,2,3,5].index(i)]
 points=[]
 for field,marker in [('student_before','o'),('student_analog','D')]:
  x=rates(name,field,'output_bound_fraction').mean();y=np.mean([r['perplexity'] for r in metrics[name][field]])
  points.append((x,y));ax.scatter(x,y,marker=marker,s=28,facecolors='none' if marker=='o' else color,edgecolors=color)
 ax.annotate('',xy=points[1],xytext=points[0],arrowprops=dict(arrowstyle='->',color=color,shrinkA=4,shrinkB=5))
 ax.plot([],[],color=color,label=labels[i])
ax.set(xscale='log',yscale='log',xlabel='Outputs at either bound (%)',ylabel='FineWeb PPL')
ax.legend(loc='upper left',frameon=False)
save(fig,'focus_both')
# matched performance, vertically stacked
data=pd.read_csv(new/'metrics.csv');test=data.query("split=='wikitext'")
fig,axes=plt.subplots(2,1,figsize=(W,4.5),layout='constrained',sharex=True,sharey=True)
chosen=['ideal','analog_curve','analog_full','narrow-curve','narrow-full-s0.01']
for ax,weight,title in zip(axes,['gaussian','pcm'],['Saved linear weights','PCM programming noise']):
 for j,ck in enumerate(['initial','best']):
  rows=test.query('weights==@weight and checkpoint==@ck')
  if ck=='best':rows=rows[rows.trained==rows.deployment]
  rows=rows.set_index('deployment').loc[chosen]
  ax.bar(np.arange(5)+(j-.5)*.36,rows.ppl_mean,.35,yerr=rows.ppl_sd,color=['#aaa','#0072B2'][j],label=['Before','After'][j],capsize=2)
 ax.axhline(14.286953,ls='--',color='#ad4e24',label='Teacher')
 ax.set(yscale='log',ylabel='WikiText-2 PPL',title=title)
axes[0].legend(ncol=3,frameon=False,loc='upper left')
axes[1].set(xticks=range(5),xticklabels=['Exact','Wider\nclean','Wider\nnoisy','Narrow\nclean','Narrow\nnoisy'])
save(fig,'matched_finetuning')
# training
fig,axes=plt.subplots(2,1,figsize=(W,4),layout='constrained',sharex=True)
for i in [0,2,3,5]:
 name=names[i];c=colors[0 if i%3==0 else 1];ls='-' if i<3 else '--'
 h=pd.DataFrame(metrics[name]['training']);b=h.groupby((h.step-1)//256)[['step','kl']].mean()
 axes[0].plot(b.step/24576,b.kl,c=c,ls=ls,label=labels[i])
 d=old/name if (old/name).exists() else new/name
 v=pd.read_json(d/'validation_history.jsonl',lines=True)
 axes[1].plot(v.step/24576,v.nll,c=c,ls=ls)
axes[0].set_ylabel('Training KL');axes[1].set(ylabel='Validation NLL',xlabel='Epoch progress')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=1,frameon=False)
save(fig,'01_train_and_validation')
# curves
fig,axes=plt.subplots(3,1,figsize=(W,4.5),layout='constrained',sharex=True,sharey=True)
for ax,sigma in zip(axes,[.01,.1,1.]):
 d=root/'artifacts'/('silu-noise-curves-high' if sigma==1 else 'silu-noise-curves')
 meta=json.loads((d/'manifest.json').read_text());idx=meta['noise_values'].index(sigma)
 z=np.load(d/'curve_samples.npz');x=z['layer0_full_x'];k=f'layer0_full_analog_full_{idx}_'
 ax.fill_between(x,z[k+'mean']-z[k+'sd'],z[k+'mean']+z[k+'sd'],color='#9fcab9',alpha=.7)
 ax.plot(x,z['layer0_full_ideal'],'--',c='#333',label='Digital')
 ax.plot(x,z[k+'mean'],c='#007252',label='Analog mean')
 ax.set(ylabel='Output',title=f'σ = {sigma:g}')
axes[0].legend(frameon=False);axes[-1].set_xlabel('Layer-zero input')
save(fig,'03_layer0_silu_noise')
# circuit path readable at column size
fig,ax=plt.subplots(figsize=(W,3.5));fig.subplots_adjust(left=.02,right=.98,top=.97,bottom=.04)
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for x,title,items in [(.25,'Digital activation',['Analog gate','ADC','Digital SiLU','DAC','Multiply → down']),(.75,'Analog activation',['Analog gate','Analog SiLU','Multiply → down'])]:
 ax.text(x,.95,title,ha='center',fontsize=9)
 ys=np.linspace(.82,.1,len(items))
 for y,label in zip(ys,items):
  ax.text(x,y,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.4',fc='#e1ece8',ec='#536b64'))
 for a,b in zip(ys[:-1],ys[1:]):ax.annotate('',xy=(x,b+.045),xytext=(x,a-.045),arrowprops=dict(arrowstyle='->',color='#536b64'))
save(fig,'02_gated_ffn')
# summary audit data
rows=[]
for name in names:
 for field in ['student_before','student_analog']:
  for key in ['input_saturation_fraction','output_bound_fraction']:
   a=rates(name,field,key)
   rows.append(dict(model=name,stage=field,metric=key,first10=a[:,:10].mean(),last10=a[:,-10:].mean(),all_layers=a.mean()))
pd.DataFrame(rows).to_csv(out/'layer_saturation_summary.csv',index=False)
