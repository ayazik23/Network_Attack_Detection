from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--evidence',default='final_evidence');p.add_argument('--out',default='figures');a=p.parse_args()
r=Path(a.evidence);o=Path(a.out);o.mkdir(parents=True,exist_ok=True)
t=pd.read_csv(r/'stage4_results/test_runs.csv');v=pd.read_csv(r/'stage3_results/validation_results.csv')
models=['RF','WRF','XGB']; classes=['Benign','LOIC-HTTP','HOIC','LOIC-UDP']; colors=['#3575a8','#d18635','#47866c']
assert len(t)==15 and all(set(t[t.model==m].seed)==set(range(42,47)) for m in models)
g=t.groupby('model')[t.select_dtypes('number').columns].mean().reindex(models);s=t.groupby('model')[t.select_dtypes('number').columns].std().reindex(models)
def save(fig,name):
 fig.tight_layout();fig.savefig(o/(name+'.png'),dpi=220,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(13,4))
for i,m in enumerate(models):
 c=pd.read_csv(r/f'stage4_results/{m}_confusion_seed42.csv',index_col=0).values
 assert np.array_equal(c.sum(1),[1042740,115129,30512,340])
 z=100*c/c.sum(1,keepdims=True);ax[i].imshow(z,vmin=0,vmax=100,cmap='Blues')
 for j in range(4):
  for k in range(4):ax[i].text(k,j,f'{c[j,k]:,}\n{z[j,k]:.2f}%',ha='center',va='center',fontsize=7,color='white' if z[j,k]>50 else 'black')
 ax[i].set(xticks=range(4),yticks=range(4),xticklabels=classes,yticklabels=classes,title=m,xlabel='Predicted',ylabel='Actual');ax[i].tick_params(axis='x',rotation=45)
save(fig,'01_confusion_matrices')
fig,ax=plt.subplots(2,3,figsize=(12,7))
for a,k,title in zip(ax.flat,['macro_f1','balanced_accuracy','accuracy','benign_fpr','udp_recall','macro_AP'],['Macro F1','Balanced accuracy','Accuracy','Benign FPR','UDP recall','Macro AP']):
 a.bar(models,g[k]*100,yerr=s[k]*100,color=colors,capsize=4);a.set(title=title,ylabel='%');a.set_ylim(0,max(100 if k!='benign_fpr' else .05,(g[k]+s[k]).max()*105))
save(fig,'02_test_metrics')
fig,ax=plt.subplots(1,3,figsize=(12,4))
for a,k in zip(ax,['precision','recall','f1']):
 for i,m in enumerate(models):a.bar(np.arange(4)+(i-1)*.25,[g.loc[m,c+'_'+k]*100 for c in classes],.25,label=m,color=colors[i])
 a.set(xticks=range(4),xticklabels=classes,ylim=(0,105),title=k.title(),ylabel='%');a.tick_params(axis='x',rotation=45)
ax[0].legend();save(fig,'03_class_metrics')
w=pd.concat([v[v.id=='RF_03'],v[v.kind=='WRF']]).sort_values('alpha')
fig,ax=plt.subplots(1,3,figsize=(12,3.5))
for a,k in zip(ax,['macro_f1','udp_recall','benign_fpr']):
 a.plot(w.alpha,w[k]*100,'o-',color=colors[0]);a.set(xlabel='Weight exponent alpha',ylabel='%',title=k);a.grid(alpha=.25)
save(fig,'04_validation_weighting')
fig,ax=plt.subplots(figsize=(6,4))
for i,k in enumerate(['fit_seconds','predict_seconds']):ax.bar(np.arange(3)+(i-.5)*.35,g[k],.35,yerr=s[k],capsize=4,label=k)
ax.set(xticks=range(3),xticklabels=models,ylabel='Seconds');ax.legend();save(fig,'05_runtime')
b=json.loads((r/'stage4_results/paired_bootstrap.json').read_text());fig,ax=plt.subplots(1,3,figsize=(11,3))
for a,k in zip(ax,['macro_f1','udp_recall','benign_fpr']):
 lo,hi=np.array(b['intervals'][k])*100;point=b['mean_differences'][k]*100
 a.axvline(0,color='gray',ls='--');a.plot([lo,hi],[0,0],lw=3);a.scatter(point,0,color='black');a.set(title=k,xlabel='WRF − RF (percentage points)',yticks=[]);a.grid(alpha=.2)
save(fig,'06_bootstrap_intervals')
g.to_csv(o/'test_means.csv');s.to_csv(o/'test_std.csv')
print('Created six figures and summary tables.')
