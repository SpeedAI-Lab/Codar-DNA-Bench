"""Export the editable LaTeX data rows. No inference, no conversion of NA to zero."""
import csv,re
from pathlib import Path
root=Path(__file__).resolve().parents[1];folder=root/'figure_data'
def extract(name):
 s=(root/'manuscript'/(name+'.tex')).read_text()
 for key,val in re.findall(r'\\newcommand\{\\(\w+)\}\{([^{}\n]*)\}',s):s=s.replace('\\'+key+'{}',val)
 for key,val in re.findall(r'\\newcommand\{\\(StrTest|StrTrain|TabAtomicRows|TabHomologySensRows)\}\{%\n(.*?)\n\}',s,re.S):s=s.replace('\n\\'+key+'\n','\n'+val+'\n')
 def clean(x):
  x=x.replace(r'\phantom{T}','').replace(r'\\',' ')
  for a,b in [(r'\&','&'),(r'\%','%'),(r'\_','_'),(r'\,',' '),(r'\ ',' '),(r'\pm','±'),(r'\times','×'),(r'\Delta','Δ'),(r'\tau','τ'),(r'\le ','≤ '),(r'\ge ','≥ '),(r'\to','→'),(r'\in','∈'),(r'\!',''),(r'\{','⟨'),(r'\}','⟩'),('~',' '),('$',''),('---','—'),('--','–'),(r'\allowbreak{}',''),('{,}',','),(r'\\',' ')]:x=x.replace(a,b)
  x=re.sub(r'\\multicolumn\{\d+\}\{.\}', '',x);x=re.sub(r'\\(?:textbf|textit|shortstack|mathrm|texttt|text|mathbf|codepath)(?:\[[lcr]\])?','',x).replace('{','').replace('}','').replace('⟨','{').replace('⟩','}')
  return ' '.join(x.split())
 result=[]
 for block in re.findall(r'\\toprule(.*?)\\bottomrule',s,re.S):
  block=re.sub(r'\\(?:midrule|cmidrule(?:\(lr\))?\{[^}]+\}|addlinespace\[.*?\])','',block); block=re.sub(r'\\citep\{.*?\}','',block)
  rows=[[clean(x) for x in re.split(r'(?<!\\)&',r)]for r in re.split(r'\\\\\s*\n',block) if r.strip()];result.append(rows)
 return result
main=extract('arxiv_main');sup=extract('supplement');assert sup[7][0]==sup[8][0];sup[7].extend(sup.pop(8)[1:]);assert (len(main),len(sup))==(8,10)
main[3][:2]=[['Method']+[g+' | '+v for g in ['Fixed','Variable'] for v in main[3][1][1:4]]];main[4][0].append('Additional common-valid scores');main[4][0][5:7]=['Stratified 95% CI and p','Unified 95% CI and p'];source=(root/'manuscript/arxiv_main.tex').read_text();note=re.search(r'Claude scored (\d+\.\d+) and Kimi (\d+\.\d+)',source);assert note
for r in main[4][1:]:r.append(f'Claude {note[1]}; Kimi {note[2]}' if r[0].lower().startswith('common-valid') else '')
sup[-1][0][3]='Disjoint (n=308) Calib.'
for prefix,blocks,shapes in [('table',main,[(8,5),(5,5),(8,8),(7,7),(8,8),(10,8),(14,8),(7,6)]),('tableS',sup,[(7,3),(8,6),(12,4),(20,8),(16,9),(6,4),(1,6),(59,8),(18,13),(6,11)])]:
 for i,(rows,(n,k)) in enumerate(zip(blocks,shapes),1):
  assert len(rows)==n+1 and all(len(r)==k and r[0] for r in rows) and len(set(rows[0]))==k,(prefix,i,rows[:2],len(rows),[len(r)for r in rows]);files=list(folder.glob(f'{prefix}{i}_*.csv'));assert len(files)==1
  assert all('\\' not in x for row in rows for x in row), (prefix,i,'residual markup')
  with open(files[0],'w',newline='',encoding='utf8') as f:csv.writer(f).writerows(rows)
  with open(files[0],newline='',encoding='utf8') as f:assert list(csv.reader(f))==rows
  print(prefix,i,n,k)
