"""Generate the paired-interval figure from summary.json. Optional Pillow and a Chinese font."""
import argparse,json,os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent
FONT=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
P=2
INK='#172e45';MUTED='#50667a';LIGHT='#dce5ec';DEEP='#08615e'
def draw_plot(summary,dest,regular,bold):
    im=Image.new('RGB',(1140*P,846*P),'white')
    pen=ImageDraw.Draw(im)
    fonts={}
    def text(x,y,s,n=18,color=INK,heavy=False,align='lm'):
        k=(heavy,n)
        if k not in fonts:fonts[k]=ImageFont.truetype(str(bold if heavy else regular),n*P)
        font=fonts[k]
        pen.text((int(x*P),int(y*P)),s,fill=color,font=font,anchor=align)
    def line(x,y,X,Y,c,w=1):
        pen.line((round(x*P),round(y*P),round(X*P),round(Y*P)),fill=c,width=max(1,round(w*P)))
    def rect(a,b,c,d,fill):
        pen.rectangle((a*P,b*P,c*P,d*P),fill=fill)
    d=summary['datasets']['test']['paired']
    rect(0,0,1140,7,DEEP)
    text(34,49,'循环推理和选项增强各带来了多少变化？',31,INK,True)
    text(35,91,'中文 LogiQA 2.0   /   1,594 题   /   相同的 3 个训练种子   /   按题干配对重采样 10,000 次',18,MUTED)
    def fmt(x):return f'{x:+.2f}'.replace('-','−')
    def panel(top,title,rows,ticks,lo,hi):
        x0=447; x1=837
        def X(v):return x0+(v-lo)*(x1-x0)/(hi-lo)
        rect(28,top,1112,top+46,'#edf4f6')
        text(42,top+22,title,19,DEEP,True)
        text((x0+x1)*.5,top+22,'差值（百分点）',17,MUTED,True,'mm')
        text(1088,top+22,'平均差值    [95% 区间]',17,MUTED,True,'rm')
        bottom=top+57+len(rows)*47
        for idx in range(1,len(rows)):
            y=top+57+47*idx
            line(40,y,1100,y,'#eef2f5')
        for t in ticks:
            val=X(t)
            line(val,top+54,val,bottom,MUTED if t==0 else LIGHT,1.5 if t==0 else 1)
            text(val,bottom+18,str(t).replace('-','−'),15,MUTED,False,'mm')
        for j,(label,key) in enumerate(rows):
            row=d[key]
            mean=row['pp'];a,b=row['ci95']
            assert lo<=a<=mean<=b<=hi,(key,a,b)
            y=top+80+47*j
            color='#067169' if a>0 else ('#ae502c' if b<0 else '#486588')
            text(42,y,label,18,INK,heavy=j==0)
            line(X(a),y,X(b),y,color,2.6)
            for v in (a,b):line(X(v),y-6,X(v),y+6,color,2.3)
            cx=X(mean);r=5.7
            pen.ellipse(((cx-r)*P,(y-r)*P,(cx+r)*P,(y+r)*P),fill=color)
            text(942,y,fmt(mean),18,color,True,'rm')
            text(1094,y,f'[{fmt(a)}, {fmt(b)}]',16,INK,False,'rm')
    panel(122,'A   原序准确率，前者减去后者',[
        ('独立训练的三步  −  独立训练的单遍','loop-single'),
        ('三步训练权重，跑三步  −  跑一步','loop-loopK1'),
        ('单遍训练权重，跑三步  −  跑一步','singleK3-single'),
        ('固定三步  −  同层数预算的换序复答','loop-budget'),
        ('三步提前退出  −  固定三步','live-loop')],[-3,-2,-1,0,1,2,3],-3.23,3.23)
    panel(467,'B   单遍训练，换序增强减去原序训练',[
        ('原序准确率','single-noaug'),('四种顺序平均准确率','single_mean-noaug_mean'),
        ('四种顺序都选中同一内容的比例','single_consistent-noaug_consistent'),
        ('四种顺序都答对的比例','single_all-noaug_all')],[-3,0,3,6,9,12,15],-3.5,15.5)
    line(28,763,1112,763,LIGHT)
    text(35,790,'点为平均差值，线为 95% 配对区间。区间跨过 0 时，答题结果仍与两种方案无差异相容。',17,INK)
    text(35,819,'上下两图的横轴刻度不同。A 的首行为主检验，B 为追加消融。区间只反映固定三组权重时的题目抽样波动。',16,MUTED)
    im.save(dest,optimize=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--font',type=Path,default=FONT/'msyh.ttc')
    a.add_argument('--bold',type=Path,default=FONT/'msyhbd.ttc')
    ns=a.parse_args()
    draw_plot(json.loads((HERE/'summary.json').read_text('utf-8')),HERE/'effects.png',ns.font,ns.bold)
