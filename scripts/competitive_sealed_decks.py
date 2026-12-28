"""How often the Deck Builder's best deck changes when the Bo1 card values move by X - C (competitive-only minus regular)."""
import sys, copy, numpy as np, polars as pl
from concurrent.futures import ProcessPoolExecutor
R=sys.argv[1]
_S={}
def setup(s):
    if s in _S: return _S[s]
    from sealed_lab.deck import builder as B
    m=B.load_model(s); v=pl.read_parquet(f"{R}/comp/{s}_vals.parquet"); n=m.cards.sort("card_id")["name"].to_list(); at={x:i for i,x in enumerate(n)}
    m2=copy.copy(m); m2._draws=dict(m._draws); d=dict(m._draws["bo1"]); b=np.array(d["beta"],copy=True)
    for name,x in v.select("name","d").iter_rows(): b[:,at[name]]+=x/25
    d["beta"]=b; m2._draws["bo1"]=d; _S[s]=(B,m,m2); return _S[s]
def one(j):
    s,did,pool=j; B,m,m2=setup(s); sp=lambda dk:{c:k for c,k in dk.items() if not m._is_basic[c] and not m._ca.is_land[c]}
    a=B.build(m,pool,"bo1",n_decks=1,families=False).decks[0]; x=B.build(m2,pool,"bo1",n_decks=1,families=False).decks[0]
    f=lambda e:{int(c.card_id):int(c.count) for c in e.cards if c.card_id is not None}
    da,dx=f(a),f(x)
    sa,sx=sp(da),sp(dx); diff=sum(max(0,k-sa.get(c,0)) for c,k in sx.items())
    cx=B.Ctx(m2,"bo1"); ca=B.Ctx(m,"bo1"); sg=lambda t:1/(1+np.exp(-t))
    L=lambda dk:sum(k for c,k in dk.items() if m._is_basic[c] or m._ca.is_land[c])
    return s,did,diff,(sg(cx.logit(dx))-sg(cx.logit(da)))*100,sg(ca.logit(da))*100,sg(cx.logit(dx))*100,L(da),L(dx),B.deck_diff(ca,da,dx)
if __name__=="__main__":
    js=[]
    for s,k in(("FRA",120),("TRK",80)):
        c="/".join((R,"home","sets",s,"corpus")); g=pl.read_parquet(c+"/games.parquet",columns=["draft_id","event"]).filter(pl.col("event")=="ArenaDirect_Sealed")["draft_id"].unique().sort()
        ids=np.random.default_rng(3).choice(g.to_numpy(),k,replace=False).tolist(); p=pl.scan_parquet(c+"/pools.parquet").filter(pl.col("draft_id").is_in(ids)).collect()
        for i in ids:
            q={int(a):int(b) for a,b in p.filter(pl.col("draft_id")==i).select("card_id","n").iter_rows()}
            if 75<=sum(q.values())<=100: js.append((s,i,q))
    import time; t=time.time()
    with ProcessPoolExecutor(9) as ex: r=list(ex.map(one,js,chunksize=3))
    d=pl.DataFrame(r,schema=["set","id","spells_changed","gain_pp","est_today","est_x","lands_today","lands_x","dd"],orient="row"); d.write_parquet(f"{R}/comp/decks.parquet")
    print(d.group_by("set").agg(pools=pl.len(),same=(pl.col("spells_changed")==0).mean(),one=(pl.col("spells_changed")==1).mean(),two_plus=(pl.col("spells_changed")>=2).mean(),five_plus=(pl.col("spells_changed")>=5).mean(),mean_changed=pl.col("spells_changed").mean(),gain_mean=pl.col("gain_pp").mean(),gain_max=pl.col("gain_pp").max(),est_today=pl.col("est_today").mean(),est_x=pl.col("est_x").mean(),lt=pl.col("lands_today").mean(),lx=pl.col("lands_x").mean()).to_dicts(), round(time.time()-t))
