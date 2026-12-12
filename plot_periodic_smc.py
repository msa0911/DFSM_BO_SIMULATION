"""Generate manuscript-style SMC figures. Run: py plot_periodic_smc.py"""
from pathlib import Path
import json
import numpy as np
from scipy.signal import cont2discrete
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulate_online_fuzzy import (Scheduler, GAIN_RULES, WIDTH_RULES, OUTPUT_MF,
                                   INPUT_CENTERS, Y, mamdani)
from tune_hip_knee_smc import JointTrial, DT

ROOT = Path(__file__).resolve().parent
BO = json.loads((ROOT/"smc_bo_refined_200.json").read_text())
COLORS = ["#284d77","#c16a28","#328176","#9c4c6b","#6b65a2"]
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"axes.prop_cycle":plt.cycler(color=COLORS)})


def rectified_reference(trial,joint):
    # Paper's 12^3/(s+12)^3 filter. Warm up for five periods before recording.
    w=12.
    A=np.array([[0.,1,0],[0,0,1],[-w**3,-3*w*w,-3*w]])
    B=np.array([[0.],[0.],[w**3]])
    ad,bd,*_=cont2discrete((A,B,np.eye(3),np.zeros((3,1))),DT)
    state=np.zeros(3)
    for i in range(-int(10*np.pi/DT),len(trial.samples)):
        raw=max(0.,10*np.sin(i*DT)) if joint=="hip" else min(0.,20*np.sin(i*DT+np.pi))
        if i>=0:
            trial.samples[i][:4]=[*state,float(A[-1]@state+w**3*raw)]
        state=ad@state+bd[:,0]*raw
    trial.initial=trial.samples[0][:3]


class SnapshotScheduler(Scheduler):
    def __init__(self,bounds,index):
        super().__init__(bounds,"narrowing")
        self.index=index
        self.step=0

    def __call__(self,s,e):
        if self.step==self.index:
            self.inputs=np.clip([.0512*s,.0000256*50*(s-self.filtered_s),
                                 50*e,.05*50*(e-self.filtered_e)],-1,1)
        self.step+=1
        return super().__call__(s,e)


def panels(rows,height):
    return plt.subplots(rows,2,figsize=(8,height),constrained_layout=True,squeeze=False)


def generate(profile,out):
    out.mkdir(parents=True,exist_ok=True)
    tracking,ta=panels(2,4.5)
    command,ca=panels(1,2.8)
    adaptation,aa=panels(2,4.6)
    fuzz,fa=panels(4,7.8)
    defuzz,da=panels(2,4.8)
    sample=10250
    summary={}
    for col,joint in enumerate(("hip","knee")):
        trial=JointTrial(joint,False)
        if profile=="rectified": rectified_reference(trial,joint)
        bounds=BO[joint]["ranges"]
        sched=SnapshotScheduler(bounds,sample)
        fixed=BO[joint]["best_tested"]
        ft,dt=[],[]
        mf=trial.evaluate(fixed["K"],fixed["phi"],trace=ft)
        md=trial.evaluate(None,None,scheduler=sched,trace=dt)
        f,d=np.asarray(ft),np.asarray(dt)
        t=d[:,0]
        summary[joint]={"fixed":mf,"dual":md,"bounds":bounds}
        for axes in (ta,ca,aa,fa,da): axes[0,col].set_title(joint.capitalize())
        ta[0,col].plot(t,d[:,2],label="Simulated",lw=1.8)
        ta[0,col].plot(t,d[:,1],"--",label="Desired",lw=1.0)
        ta[1,col].plot(t,f[:,3],label="Fixed SMC",lw=.65)
        ta[1,col].plot(t,d[:,3],label="Dual fuzzy SMC",lw=.65)
        for ax in ta[:,col]:
            ax.axvspan(4,7,color="0.5",alpha=.09)
            ax.axvspan(10,15,color="0.5",alpha=.09)
        window=(t>=9.5)&(t<=12)
        for data,name in ((f,"Fixed SMC"),(d,"Dual fuzzy SMC")):
            ca[0,col].plot(t[window],data[window,6],lw=.7,label=name)
        for ax,idx,key in ((aa[0,col],4,"K"),(aa[1,col],5,"phi")):
            ax.plot(t,d[:,idx],lw=.45)
            for edge in ("min","max"): ax.axhline(bounds[key+"_"+edge],color="0.4",ls=":",lw=.8)
        xx=np.linspace(-1,1,201)
        for row,(label,value) in enumerate(zip(("S","dS/dt","e","de/dt"),sched.inputs)):
            ax=fa[row,col]
            for center,name,color in zip(INPUT_CENTERS,("NL","NM","ZE","PM","PL"),COLORS):
                ax.plot(xx,np.maximum(0,1-2*abs(xx-center)),color=color,label=name,lw=1.1)
                level=max(0,1-2*abs(value-center))
                if level>0: ax.plot(value,level,"o",color=color,ms=4,clip_on=False)
            ax.axvline(value,color="0.2",ls=":",lw=.9)
            ax.set(xlim=(-1.03,1.03),ylim=(-.04,1.06),xlabel=f"Normalized {label}  ({value:.3f})")
        for row,(key,rules,label) in enumerate((("K",GAIN_RULES,"Switching gain (V)"),("phi",sched.rules,"Thickness (deg/s²)"))):
            x,v=sched.inputs[2*row:2*row+2]
            mus=np.maximum(0,1-2*abs(INPUT_CENTERS-x))
            dvs=np.maximum(0,1-2*abs(INPUT_CENTERS-v))
            heights=np.zeros(5)
            np.maximum.at(heights,rules,np.minimum.outer(mus,dvs))
            aggregate=np.minimum(heights[:,None],OUTPUT_MF).max(axis=0)
            lo,hi=bounds[key+"_min"],bounds[key+"_max"]
            y=lo+(hi-lo)*Y
            crisp=lo+(hi-lo)*mamdani(x,v,rules)
            np.testing.assert_allclose(crisp,d[sample,4+row])
            ax=da[row,col]
            for curve,name,color in zip(OUTPUT_MF,("VL","L","M","H","VH"),COLORS):
                ax.plot(y,curve,label=name,color=color,lw=.85)
            ax.fill_between(y,0,aggregate,color="0.2",alpha=.3)
            ax.axvline(crisp,color="black",ls="--",lw=1.3)
            ax.set(xlabel=f"{label}   centroid = {crisp:.2f}",ylim=(0,1.05))
    for axes,labels in ((ta,("Angle (deg)","Error (deg)")),(ca,("Controller input (V)",)),
                        (aa,("Switching gain (V)","Thickness (deg/s²)"))):
        for ax in axes[-1]: ax.set_xlabel("Time (s)")
        for ax,label in zip(axes[:,0],labels): ax.set_ylabel(label)
    for ax in (ta[0,0],ta[1,0],ca[0,0]): ax.legend(fontsize=8)
    for fig,axes in ((fuzz,fa),(defuzz,da)):
        for ax in axes[:,0]: ax.set_ylabel("Membership")
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncols=5,frameon=False)
    fuzz.suptitle("Input memberships at 10.25 s")
    defuzz.suptitle("Aggregated output and centroid at 10.25 s")
    for fig,name in ((tracking,"tracking"),(command,"controller_inputs"),(adaptation,"parameter_adaptation"),
                     (fuzz,"fuzzification"),(defuzz,"defuzzification")):
        for ext in ("pdf","png"): fig.savefig(out/(name+"."+ext),dpi=180)
        plt.close(fig)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    generate("measured",ROOT/"results")
    generate("rectified",ROOT/"results"/"rectified_sinusoid")
