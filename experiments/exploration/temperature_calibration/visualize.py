"""Pure Python + NumPy. Generate standalone SVGs from saved run records."""
import argparse
from pathlib import Path
import json
import html
import numpy as np
from .run import ROOT, STRATEGY, METHODS

NAVY, BLUE, GREEN, ORANGE, GRAY, GRID = '#102a43','#315bb4','#008477','#c45224','#46617a','#dae2ea'
COLORS=[BLUE,GREEN,ORANGE]
NAMES=['原始概率','全局温度','熵自适应']
TITLES={'base':'Base','sft':'SFT','listwise':'Listwise'}

class Figure:
    def __init__(self,w,h):
        self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
                '<rect width="100%" height="100%" fill="white"/>']
    def label(self,x,y,s,size=23,c=NAVY,anchor='middle',bold=False):
        self.s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" font-size="{size}" font-family="Arial, Hiragino Sans GB, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="{c}">{html.escape(str(s))}</text>')
    def path(self,xy,c,sw=3,dash='none'):
        pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
        self.s.append(f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="{sw}" stroke-dasharray="{dash}" stroke-linejoin="round"/>')
    def ylabel(self,x,y,s):
        self.s.append(f'<g transform="translate({x},{y}) rotate(-90)">')
        self.label(0,0,s,21,GRAY)
        self.s.append('</g>')
    def dot(self,x,y,r,c):
        self.s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="white" stroke-width="1.4"/>')
    def legend(self,x,y,labels,colors):
        for i,(label,c) in enumerate(zip(labels,colors)):
            self.path([(x+i*222,y-8),(x+i*222+36,y-8)],c,5)
            self.label(x+i*222+46,y,label,24,c,'start',True)
    def save(self,p):
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_text('\n'.join(self.s+['</svg>']),encoding='utf8')


def lines(runs,path):
    f=Figure(1560,532)
    f.legend(590,40,['SFT','Listwise'],[BLUE,GREEN])
    axes=[('验证集准确率','accuracy',[84,86,88,90]),('原始校准误差','ece',[2,4,6,8]),('全局温度','temperature',[1.,1.25,1.5,1.75])]
    for j,(title,key,ticks) in enumerate(axes):
        left=92+510*j
        f.label(left+188,105,title,29,bold=True)
        y=lambda v:418-259*(v-ticks[0])/(ticks[-1]-ticks[0])
        for t in ticks:
            f.path([(left,y(t)),(left+366,y(t))],GRID,2)
            f.label(left-15,y(t)+8,f'{t:.2f}' if j==2 else f'{t}%',21,GRAY,'end')
        for k in range(4):
            f.label(left+122*k,460,k+1,22,GRAY)
        f.label(left+183,505,'训练轮次',22,GRAY)
        for name,c in zip(['sft','listwise'],[BLUE,GREEN]):
            points=[]
            for i,d in enumerate(runs[name]['epochs'].values()):
                v=d['temperature'] if j==2 else d['validation_oof']['uncalibrated'][key]*100
                points.append((left+122*i,y(v)))
            f.path(points,c,4)
            for x,v in points:
                f.dot(x,v,8,c)
    f.save(path/'epochs.svg')


def calibration_figures(runs,path,final):
    split='test' if final else 'validation_oof'
    n=len(runs)
    f=Figure(520*n,600)
    f.legend(260*n-316,43,NAMES,COLORS)
    for j,(name,run) in enumerate(runs.items()):
        x=lambda v:94+520*j+388*v
        y=lambda v:497-388*v
        f.ylabel(23+520*j,307,'实际准确率')
        f.label(x(.5),87,TITLES[name],27,bold=True)
        for t in [0,.25,.5,.75,1]:
            f.path([(x(0),y(t)),(x(1),y(t))],GRID,1.6)
            f.path([(x(t),y(0)),(x(t),y(1))],GRID,1.6)
            f.label(x(t),535,f'{t:.0%}',20,GRAY)
            f.label(x(0)-12,y(t)+6,f'{t:.0%}',20,GRAY,'end')
        f.path([(x(0),y(0)),(x(1),y(1))],GRAY,2,'8 6')
        stats=run['test'] if final else run['epochs'][str(run['best_epoch'])][split]
        for m,c in zip(METHODS,COLORS):
            for b in stats[m]['bins']:
                f.dot(x(b['confidence']),y(b['accuracy']),3+12*(b['count']/stats[m]['sample_count'])**.5,c)
        f.label(x(.5),579,'平均置信度',22,GRAY)
    f.save(path/'reliability.svg')
    f=Figure(520*n,760)
    f.legend(260*n-205,40,['预测正确','预测错误'],[GREEN,ORANGE])
    for j,(name,run) in enumerate(runs.items()):
        l=94+j*520
        f.label(l+193,88,TITLES[name],27,bold=True)
        for k,m in enumerate(METHODS[:2]):
            p=ROOT/name/run['run_id']/'eval'/split/m/STRATEGY/'predictions.jsonl'
            rows=[json.loads(s) for s in p.read_text().splitlines()]
            hit=np.array([r['gold_id']==r['prediction_id'] for r in rows])
            conf=np.array([max(r['probabilities']) for r in rows])
            y=350+304*k
            f.ylabel(23+520*j,y-102,'组内样本占比')
            f.label(l+192,y-227,NAMES[k],23,GRAY)
            for t in [0,.5,1]:
                f.path([(l,y-t*204),(l+390,y-t*204)],GRID,1.7)
                f.label(l-11,y-t*204+6,f'{t:.0%}',19,GRAY,'end')
            for ix,c in zip([hit,~hit],[GREEN,ORANGE]):
                hist,_=np.histogram(conf[ix],np.linspace(0,1,11))
                pts=[]
                for i,h in enumerate(hist/max(1,ix.sum())):
                    pts.extend([(l+i*39,y-204*h),(l+(i+1)*39,y-204*h)])
                f.path(pts,c,4)
            for t in [0,.5,1]:
                f.label(l+390*t,y+28,f'{t:.0%}',20,GRAY)
        f.label(l+192,733,'置信度',23,GRAY)
    f.save(path/'confidence.svg')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    args=parser.parse_args()
    def read(model):
        return json.loads((ROOT/model/args.run_id/'run.json').read_text())
    final='test' in read('sft')
    runs={m:read(m) for m in (TITLES if final else ['sft','listwise'])}
    path=ROOT/'sft'/args.run_id/'analysis'/'figures'
    lines(runs,path)
    calibration_figures(runs,path,final)
    f=Figure(1210,508)
    f.legend(298,42,NAMES,COLORS)
    for j,(name,d) in enumerate(runs.items()):
        stats=d['test'] if final else d['epochs'][str(d['best_epoch'])]['validation_oof']
        f.label(30,148+j*137,TITLES[name],26,NAVY,'start',True)
        for k,(m,c) in enumerate(zip(METHODS,COLORS)):
            v=stats[m]['ece']
            x=184+v*(1840 if final else 11800)
            y=105+137*j+34*k
            f.path([(184,y),(x,y)],c,23)
            f.label(x+12,y+7,f'{v:.2%}',22,c,'start',True)
    f.save(path/'ece.svg')
    print(path)

if __name__=='__main__':
    main()
