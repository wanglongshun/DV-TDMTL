"""Shared typography, axes and exports. Coordinates in points from upper left."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parents[1]
ink='#000000'; muted='#747474'; grid='#DEDEDE'; teal='#00776F'; blue='#36517A'; rf='#A8AFB5'
sets=['GDSC2','CTRPv2']; colors=[teal,blue]; symbols=['o','s']
W=510
mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'axes.edgecolor':ink,
 'axes.labelsize':9,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
 'xtick.major.width':.8,'ytick.major.width':.8,'xtick.major.size':3,'ytick.major.size':3,
 'axes.axisbelow':True,'grid.color':grid,'grid.linewidth':.45,'legend.frameon':False,
 'legend.handletextpad':.5,'legend.columnspacing':1.6,'legend.borderaxespad':0,'legend.borderpad':0,
 'savefig.facecolor':'white','lines.solid_capstyle':'round','path.simplify':False})
def start(n,h):
 global fig,H,num
 num=n;H=h;fig=plt.figure(figsize=(W/72,h/72))
 return pd.read_csv(base/f'Source/Data/original_fig{n}.csv')
def axes(x,y,w,h):
 return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(x,y,s,size=8,b=False,c=ink,ha='left',**kw):
 return fig.text(x/W,1-y/H,s,va='center',ha=ha,fontsize=size,color=c,weight='bold' if b else 'normal',**kw)
def line(x,y,x2,y2):
 fig.add_artist(Line2D([x/W,x2/W],[1-y/H,1-y2/H],color=grid,lw=.7,transform=fig.transFigure))
def panel(x,y,letter,t):
 text(x,y,letter,12,True,ink);text(x+17,y,t,10,False)
def leg(x,y,handles=None):
 if handles is None:
  handles=[Line2D([],[],ls='',marker=s,ms=5,mew=1.1,mfc=c if s=='o' else 'white',color=c,label=d) for c,s,d in zip(colors,symbols,sets)]
 fig.legend(handles=handles,ncol=len(handles),loc='center',bbox_to_anchor=(x/W,1-y/H),handlelength=1.4)
def forest(ax,xlim,ticks,labels=None):
 ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=5)
 ax.set_xlim(xlim); ax.set_xticks(ticks,labels)
 ax.grid(axis='x');ax.axvline(0,ls=(0,(4,3)),lw=.8,color=muted)
def interval(a,y,r,j,value='delta'):
 x=r[value]
 assert a.get_xlim()[0]<r.low<=x<=r.high<a.get_xlim()[1]
 a.errorbar(x,y,xerr=[[x-r.low],[r.high-x]],color=colors[j],fmt=symbols[j],ms=3.5 if num==2 else 5,mew=1.05,mfc=colors[j] if j==0 else 'white',elinewidth=1.1,capsize=2.7,zorder=4)
def finish():
 for t in fig.findobj(mpl.text.Text):
  t.set_color(ink)
 fig.canvas.draw()
 for t in fig.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  b=t.get_window_extent()
  if b.x0<0 or b.y0<0 or b.x1>fig.bbox.width or b.y1>fig.bbox.height:print('Check extent',t.get_text())
 folder=base/'Figures';folder.mkdir(exist_ok=True)
 for ext in ['pdf','svg','png']:fig.savefig(folder/f'FigS{2 if num==2 else 3}.{ext}',dpi=600)
 plt.close(fig)

