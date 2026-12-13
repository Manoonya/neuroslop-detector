"""Score-independent checks of code preservation and rewrite similarity.

These are diagnostics, not filters chosen to improve detector metrics.
"""
import difflib,html,json,re
from pathlib import Path
import pandas as pd

OUT=Path('data/external_revision');R=Path('results_revision')
def compact(s):return re.sub(r'\s+',' ',s).strip()
def main():
    h=pd.read_parquet(OUT/'human.parquet').set_index('id')
    g=pd.read_parquet(OUT/'generated.parquet');rows=[]
    for r in g.itertuples():
        source=h.loc[r.source_id];snapshot=json.loads(Path(source.snapshot).read_text())
        question=next(q for q in snapshot['items'] if str(q['question_id'])==r.source_id.rsplit('-',1)[1])
        snippets=[html.unescape(re.sub('<[^>]+>','',s)) for s in re.findall(r'<code>(.*?)</code>',question['body'],re.S)]
        snippets=[compact(s) for s in snippets if len(compact(s))>=5]
        preserved=[s in compact(r.text) for s in snippets]
        rows.append({'id':r.id,'source_id':r.source_id,'lang':r.lang,'genre':r.genre,
          'technical_pass':r.technical_pass,'hit_token_limit':r.hit_token_limit,
          'code_snippets_ge5chars':len(snippets),'snippets_present':sum(preserved),
          'all_snippets_present':all(preserved) if snippets else None,
          'char_similarity':difflib.SequenceMatcher(None,compact(source.text),compact(r.text),autojunk=False).ratio()})
    d=pd.DataFrame(rows);d.to_csv(R/'external_generation_audit.csv',index=False)
    code=d[d.code_snippets_ge5chars.gt(0)]
    report={'n':len(d),'technical_pass':int(d.technical_pass.sum()),'hit_token_limit':int(d.hit_token_limit.sum()),
      'similarity_ge_095':int(d.char_similarity.ge(.95).sum()),'with_code_snippets_ge5chars':len(code),
      'all_code_snippets_preserved':int(code.all_snippets_present.sum()),
      'limitations':'Whitespace-normalized substring preservation only. Does not verify equivalence, correctness, new added code, or facts. Similarity is a boundary diagnostic, not detector-score filtering.',
      'manual_review':[
       {'id':'new-se-english-6581-qwen3b','finding':'Перепутаны суффиксы: rewrite приписывает -ical слову geometric и -ic слову theoretical. Технический фильтр это не обнаруживает.'},
       {'id':'new-se-ru.stackoverflow-665642-qwen3b','finding':'Вместо точного сохранения CSS генерация добавляет .tooltip::after и меняет :before на ::before. Эта попытка остаётся в all_attempts.'},
       {'id':'new-se-rus-436348-qwen3b','finding':'Сохранён основной вопрос о вариантах ИТ-индустрия/индустрия ИТ, но опущен заключительный вопрос об общем правиле.'},
       {'id':'new-se-english-286450-qwen3b','finding':'Сохранён вопрос о совпадении учебных и транспортных значений coach/train; здесь при чтении явной смысловой замены не обнаружено.'},
       {'id':'new-se-physics-262530-qwen3b','finding':'Сохранён мысленный эксперимент об изменении формы планеты и стержня; корректность физической гипотезы не проверялась.'}],
      'review_scope':'Выборочная проверка помощником; не независимая экспертная разметка всего корпуса.'}
    (R/'external_generation_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
