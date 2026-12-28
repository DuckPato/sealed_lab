"""Reported numbers of docs/competitive_sealed/RESULT_2.md: card values of both models (argv: work folder holding home/ and comp/, set)."""
import sys; sys.path.insert(0,"scripts"); from pathlib import Path
import competitive_sealed_check2 as T
def main():
    import os; R=Path(sys.argv[1]); s=sys.argv[2]; os.environ["SEALED_LAB_HOME"]=str((R/"home").resolve())
    import numpy as np, polars as pl
    from sealed_lab.model import pipeline, cardvalue, validate, design
    got={}; sp={}; hm={}
    o1=pipeline.val_cache; pipeline.val_cache=lambda a,b,c,prefix="":o1(a,b,c,prefix="v"+prefix)
    o2=cardvalue.run_chain
    def rc(stages,nc,nf,d,*a,**k):
        f=o2(stages,nc,nf,d,*a,**k); got["C" if "cs2_C" in d else "X"]=(f["bo1"].coef[f["bo1"].k:f["bo1"].k+nc],f["bo1"].sigma,f["bo1"].coef[f["bo1"].k+nc:]); return f
    cardvalue.run_chain=rc
    o3=pipeline.plain_space
    def ps(i,k,t): r=o3(i,k,t); sp["s"]=r[0]; sp["cards"]=i.cards; return r
    pipeline.plain_space=ps
    o4=validate.half_masks; validate.half_masks=lambda g:hm.setdefault("m",o4(g))
    r=T.run((R/"home").resolve(),s,(R/"comp2"/f"{s}.json").resolve(),9)
    z=np.load(R/"comp"/f"{s}.npz"); z2=np.load(R/"comp2"/f"{s}.npz"); print(s,"same predictions as the first run",np.allclose(z["pX"],z2["pX"],atol=1e-6),np.allclose(z["pC"],z2["pC"],atol=1e-6))
    c=sp["cards"].sort("card_id"); ids=sp["s"].nb_ids; n=c["name"].to_numpy()[ids]; ra=c["rarity"].to_numpy()[ids]
    d=pl.DataFrame(dict(name=n,rarity=ra,C=got["C"][0][:len(ids)]*25,X=got["X"][0][:len(ids)]*25)).with_columns(d=pl.col("X")-pl.col("C")); d.write_parquet(R/"comp"/f"{s}_vals.parquet")
    print("sigma",got["C"][1],got["X"][1],"corr",np.corrcoef(d["C"],d["X"])[0,1],"mean abs diff",d["d"].abs().mean(),"sd",d["C"].std(),d["X"].std(),"over 1",(d["d"].abs()>=1).sum(),"of",d.height)
    print(d.sort("d").head(8).rows()); print(d.sort("d",descending=True).head(8).rows()); print("common/uncommon",d.filter(pl.col("rarity").is_in(["common","uncommon"])).sort(pl.col("d").abs(),descending=True).head(8).rows())
    print("structure C",np.round(got["C"][2],3).tolist()); print("structure X",np.round(got["X"][2],3).tolist())
    m=hm["m"]; gg=np.load(R/"comp"/f"{s}_g.npz"); S,N=gg["S"],gg["N"]
    for nm,k in(("A",m),("B",~m)):
        q=np.nonzero(k)[0]; w=np.random.default_rng(99); rep=np.concatenate([(lambda u:(S[q][u].sum(1)/N[q][u].sum(1)))(w.integers(0,len(q),(500,len(q)))) for _ in range(20)])
        print("half",nm,"gain",S[q].sum()/N[q].sum(),"10,000 draws 95%",np.percentile(rep,[2.5,97.5]),"share at or below zero",(rep<=0).mean())
if __name__=="__main__": main()
