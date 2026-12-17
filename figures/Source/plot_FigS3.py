from original_style import *
d=start(6,253)
a=axes(48,39,449,176)
a.set_xscale('symlog',linthresh=.1,linscale=1.5)
a.set_xlim(-.6,3.6);a.set_ylim(-.022,1.022)
a.set_xticks([-.5,-.2,-.1,-.05,0,.05,.1,.2,.5,1,2,3],['−0.5','−0.2','−0.1','−0.05','0','0.05','0.1','0.2','0.5','1','2','3'])
a.set_yticks(np.arange(6)/5,[f'{i}%' for i in range(0,101,20)])
a.grid(axis='y')
a.axvline(0,color=muted,ls=(0,(4,3)),lw=.8)
a.set_xlabel('Per-drug RMSE reduction (Tuned RF − DV-TDMTL)',labelpad=6)
a.set_ylabel('Cumulative percentage of drugs',labelpad=5)
for j,ds in enumerate(sets):
 x=np.sort(d[d.dataset==ds].rmse_forest_minus_dv.values)
 y=np.arange(1,len(x)+1)/len(x)
 a.step(np.r_[-.6,x,3.6],np.r_[0,y,1],where='post',color=colors[j],lw=1.45,ls=['-',(0,(4,2.6))][j])
 xpos=12+j*251
 line1=Line2D([xpos/W,(xpos+23)/W],[1-15/253]*2,color=colors[j],ls=['-',(0,(4,2.6))][j],lw=1.45)
 a.figure.add_artist(line1)
 text(xpos+31,15,ds,9,False,ink)
 text(xpos+73,15,f'{sum(x>0)}/{len(x)} improved ({(x>0).mean():.1%})     Median {np.median(x):.3f}')

a.text(-.049,.87,'Lower RMSE\nwith Tuned RF',ha='center',color=ink,fontsize=8)
a.text(.39,.25,'Lower RMSE\nwith DV-TDMTL',ha='center',color=ink,fontsize=8)
finish()
