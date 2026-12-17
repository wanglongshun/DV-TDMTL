from original_style import *
d=start(2,231)
panel(4,12,'A','Pooled RMSE reduction')
panel(283,12,'B','RMSE reduction by outer fold')
leg(145,33)
text(393,33,'Positive values favor DV-TDMTL',8,False,ink,'center')

a=axes(82,51,177,141)
pooled=d[d.panel=='Pooled']
names=pooled.comparator.unique()
forest(a,(-.012,pooled.high.max()+.015),[0,.05,.10,.15,.20],['0','0.05','0.10','0.15','0.20'])
a.set_yticks(range(4),names);a.set_ylim(3.45,-.55)
for i,name in enumerate(names):
 group=pooled[pooled.comparator==name]
 for _,r in group.iterrows():
  j=sets.index(r.dataset)
  interval(a,i+(j-.5)*.34 if len(group)==2 else i,r,j)

a.set_xlabel('Comparator RMSE − DV-TDMTL RMSE',labelpad=5)
b=axes(312,51,189,141)
b.set(xlim=(-.55,6.55),ylim=(-.003,.100),xticks=range(7))
b.set_yticks(np.arange(6)*.02,['0','0.02','0.04','0.06','0.08','0.10'])
b.grid(axis='y');b.spines['bottom'].set_visible(False)
b.axhline(0,ls=(0,(4,3)),lw=.8,color=muted)
for j,ds in enumerate(sets):
 g=d[(d.dataset==ds)&(d.panel=='Fold')]
 xs=g.fold+(j-.5)*.28
 b.vlines(xs,0,g.delta,colors=colors[j],lw=1.25)
 b.plot(xs,g.delta,symbols[j],ms=5,mew=1.05,mfc=colors[j] if j==0 else 'white',color=colors[j])
b.set_xlabel('Outer fold',labelpad=5)
b.set_ylabel('Tuned RF RMSE − DV-TDMTL RMSE',labelpad=3)
finish()

