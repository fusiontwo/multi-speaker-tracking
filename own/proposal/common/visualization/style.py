from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[2]
font=ROOT/'evaluation/.venv/share/fonts/Times.TTF'
if font.is_file():font_manager.fontManager.addfont(font)
font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'legend.fontsize':7.5,'xtick.labelsize':7.2,'ytick.labelsize':7.5,'axes.linewidth':.7,'axes.edgecolor':'black','figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'overnight-speaker','lines.linewidth':1,'lines.markersize':3.2,'xtick.direction':'out','ytick.direction':'out','savefig.facecolor':'white'})
colors={'Qwen':'#DE8429','Astra':'#8653A1','Spatial':'#3981B5','Acoustic':'#37935D'}
marks=dict(Qwen='o',Astra='s',Spatial='^',Acoustic='D')
names=dict(Qwen='Qwen 30B',Astra='GPT-6.2 Astra',Spatial='SRP-PHAT',Acoustic='ECAPA-TDNN')
def save(fig,folder,slug):
    for ext,meta in [('pdf',{'CreationDate':None}),('svg',{'Date':None}),('png',{})]:
        fig.savefig(folder/(slug+'.'+ext),dpi=400,metadata=meta,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
