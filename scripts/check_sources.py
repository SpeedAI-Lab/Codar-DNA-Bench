"""Compare display values to the frozen supporting records; discrepancies are printed, never repaired here."""
from pathlib import Path
import csv,json,re,collections,gzip
root=Path(__file__).resolve().parents[1]; b=root/'benchmark_release'
def get(p):return json.loads((b/p).read_text())
def table(k):
 with next((root/'figure_data').glob(k+'_*.csv')).open() as f:return list(csv.reader(f))[1:]
def rows(f):return {x['item_id']:x for x in map(json.loads,open(b/f))}
def test(label,obs,ref,unit=.000501):
 if abs(float(obs)-float(ref))>unit:print('DIFF',label,obs,ref)
with open(b/'data/audit/strchive_59loci_audit.csv') as f: db={x['Gene']:x for x in csv.DictReader(f)}
assert len(db)==len(table('tableS8'))==59
for g,split,loc,ref,canon,path,match,desc in table('tableS8'):
 x=db[g];
 if x['STRchive_GRCh38_Coord']!=loc.rstrip('*') or not split.startswith(x['Intended_Split']) or (match=='Yes')!=(x['Motif_Role']=='ref_equals_pathogenic'):print('DIFF locus',g,split,loc,match,x['STRchive_GRCh38_Coord'])
 for txt,k in [(ref,'STRchive_Reference_Motif'),(canon,'Benchmark_Canonical_Motif')]:
  if not x[k].startswith(txt.split('...')[0]):print('DIFF motif',g,k,txt,x[k])
print('S8',collections.Counter(x['Realized_Split'] for x in db.values()),collections.Counter(x['Motif_Role'] for x in db.values()))
slugs=['classical_bioinfo','llm_gpt_6_3_astra','llm_claude_opus_5_5','generator_euk_3b_base','evo2_7b_base','evo2_40b_base','evo2_7b_base_traincalib','evo2_40b_base_traincalib'];
keys='t1a_gini t1a_brier_skill t1b_group_f1 t1b_ari count_macro_exact boundary_edge_graded psv_f1 event_macro_f1 event_and_donor_acc ebi_hit_rate winkler_compactness mode_and_parents_exact switch_bp_strict haplotype_brier_skill canonical_motif_acc composition_acc boundary_1motif_acc count_dual_track t1a_auroc boundary_iou_f1'.split()
for j,m in enumerate(slugs):
 data=get(('results/audit_b2/' if m=='evo2_40b_base_traincalib' else 'results/scores/')+m+'.json')['atomic_metrics'];a={k:v for d in data.values() for k,v in d.items()}
 if j>5:continue
 for key,r in zip(keys,table('tableS4'),strict=True):test(('S4',m,key),r[2+j],a[key]);
s=get('results/diagnostics/stats_bootstrap_v1_1_10k.json')['paired'];print('paired family',len(s))
for j,row in enumerate(table('tableS2')):
 a,c=((1,0) if j<6 else ((5,4) if j==6 else (7,6)));t=s[slugs[a]+' - '+slugs[c]]['stratified_182']['T'+str(j) if 1<=j<=5 else 'Equal'];
 for v,expected in zip([row[2],*row[3].strip('[]').split(','),row[4],row[5]],[t['delta'],*t['ci95'],t['p_hw'],t['q_bh']]):test(('S2',j),v,expected,.5*10**-len(v.split('.')[-1])+.000001)
ans=rows('data/test/answers.jsonl');print('S6')
for j,m in enumerate([None,slugs[0],slugs[1],slugs[5]]):
 x=ans if m is None else rows('results/submissions/'+m+'.jsonl');print(m)
 for r in table('tableS6'):
  id=r[1].split('(')[1].rstrip(')');d=x[id].get('truth',x[id]);print(id,str(d)[:185]);
 if j in [1,2]:
  for k in [0,2]:
   c=collections.Counter();f=[]
   for id,t in ans.items():
    if 't2' not in t['truth']:continue
    tr=t['truth']['t2']['psvs'];pr=x[id]['t2']['psvs'];seen=set()
    for v in pr:
     for i,z in enumerate(tr):
      if i not in seen and abs(v['pos']-z['pos'])<=k and len(set(v['alleles'])&set(z['alleles']))>=2:seen.add(i);break
    c.update(dict(tp=len(seen),fp=len(pr)-len(seen),fn=len(tr)-len(seen)));f.append(2*len(seen)/(len(pr)+len(tr)))
   print('PSV',k,c,'item',sum(f)/len(f),'pooled',2*c['tp']/(2*c['tp']+c['fp']+c['fn']))
for x,y in zip(table('table3'),table('fig2_t2_six')):
 assert x[0]==y[0]
 for v,w in zip(x[2:],y[2:6]+y[7:]):test(('T3',x[0]),v.strip('%').replace(',',''),w,.00001)
for r in table('fig6_flank'):
 z=next(v for v in table('tableS10') if r[0]==v[0]);test(r[0],z[7],r[1]);test(r[0],z[8],r[2]);test(r[0],z[9].split()[0],r[3]);test(r[0],float(r[2])-float(r[1]),r[3],.000101)
for x in table('fig5_all17'):
 name=x[0].replace('DeepSeek-V4.1-1214','DeepSeek-V4.1-Flash-1214');v=next(r for r in table('tableS9')if r[0]==name)
 for i,k in [(1,2),(3,4),(4,5),(7,6),(8,8),(9,9),(10,11),(11,12)]:test(('S9',name,i),v[i],x[k],.00001)

master=get('results/diagnostics/paper_master_v1_1.json')
for r,k in zip(table('table4'),['no_seq_fixed1500','classical_bioinfo','evo2_7b_base_traincalib','evo2_7b_base','evo2_40b_base','caduceus_ps_traincalib','caduceus_ps']):
 for i,v in enumerate(['v1_0','varflank']):
  rr=master['t5_varflank']['models'][k][v]
  for j,metric in enumerate(['T5_Equal','boundary_1motif_acc','boundary_iou_f1']):test(('Table4',k,v,metric),r[i*3+j+1],rr[metric]*(100 if j==1 else 1),[.00501,.00501,.000501][j])
from sync_delivery_metadata import LABELS as LLM_LABELS
delivery=master['llm_provisional']['delivery']
assert set(delivery)==set(LLM_LABELS.values())
for r in table('tableS9')[1:]:
 if r[0] not in LLM_LABELS:continue
 k=LLM_LABELS[r[0]];z=delivery[k]
 # Main Table 6 displays parse-valid delivery and complete task scores; the
 # detailed conditional/token audit remains in the supplementary matrix.
 test(('valid',k),r[1].split()[0],z['deliv_n']);test(('conditional',k),r[12].split()[0],z['score_del_active_tracks'])
print('Protocol',master['b1_core_status'])
