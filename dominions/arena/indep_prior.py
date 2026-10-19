"""Build the IndependentsModel prior from the lake (TRAINING SIDE ONLY: reads the god view).
Usage: python arena/indep_prior.py <n_games> <out.json>   (games = the first n of a seed-11 shuffle;
the grader `grade_intel.py` holds out everything past that index).

Prior for the IndependentsModel: given the two visible lines (top-2 non-commander types by display
name, exact counts), what is the full garrison? Built from the lake's god view over many games and turns."""
import collections
import json
import random
import sqlite3
import sys
from multiprocessing import Pool

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

D='<REDACTED_PATH>'
c=sqlite3.connect('<REDACTED_PATH>')
NAME={int(i):n for i,n in c.execute("select id,name from BaseU")}
def visible(counter):
    by=collections.Counter()
    for tid, n in counter.items():
        by[NAME.get(tid, str(tid))] += n
    return tuple(sorted(by.most_common(2)))
def one(game):
    u=ds.dataset(D+'dominions_units.parquet').to_table(columns=['turn','province','type_id','is_commander','nation'],
        filter=(pc.field('game_id')==game)&(pc.field('nation')==0)&(pc.field('turn')<=60)).to_pandas()
    rows=[]
    for (t,p),g in u.groupby(['turn','province']):
        if t % 5 != 1:
            continue
        troops = collections.Counter(g[~g.is_commander].type_id.tolist())
        cmd = int(g.is_commander.sum())
        if not troops:
            continue
        vis = visible(troops)
        full = tuple(sorted({NAME.get(x, str(x)) for x in troops}))
        rows.append((json.dumps(vis), len(g), sum(v for _,v in vis), cmd, json.dumps(full)))
    return rows
if __name__=='__main__':
    n = int(sys.argv[1])
    games = pq.read_table(D+'dominions_games.parquet', columns=['game_id', 'campaign']).to_pandas()
    games = games[games.campaign != 'battles_night1'].game_id.tolist()
    random.Random(11).shuffle(games)
    games = games[:n]
    rows=[]
    with Pool(20) as pool:
        for i,rs in enumerate(pool.imap_unordered(one,games,chunksize=4)):
            rows+=rs
            if i % 100 == 0:
                print(i, len(rows), flush=True)
    df=pd.DataFrame(rows,columns=['vis','total','vis_n','commanders','full'])
    prior={}
    for vis,g in df.groupby('vis'):
        ratio=(g.total/g.vis_n)
        modal=g.full.value_counts(normalize=True)
        prior[vis]={'n':int(len(g)),'total_mean':float(g.total.mean()),'total_sd':float(g.total.std(ddof=0)),
                    'ratio_median':float(ratio.median()),'commanders_mean':float(g.commanders.mean()),
                    'full_modal':modal.index[0],'full_modal_p':float(modal.iloc[0])}
    glob={'ratio_median':float((df.total/df.vis_n).median()),'commanders_mean':float(df.commanders.mean()),'n':int(len(df))}
    json.dump({'schema':2,'games':len(games),'source_game_ids':[str(g) for g in games],'selection':{'seed':11,'requested_games':n,'excluded_campaign':'battles_night1'},'global':glob,'by_visible':prior},open(sys.argv[2],'w'))
    print('done rows',len(df),'pairs',len(prior),'global',glob)
