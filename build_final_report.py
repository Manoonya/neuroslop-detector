"""Build the final report (maximum ten pages) from measured artifacts."""
import json,html
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader

R=Path('results_v2/local_mps'); O=Path('output/pdf'); O.mkdir(parents=True,exist_ok=True)
Path('output/report_build').mkdir(parents=True,exist_ok=True)
F=Path('output/figures');F.mkdir(parents=True,exist_ok=True)
required=['judge_metrics.json','robustness_summary.csv','ood_metrics.csv','cc_coverage.json','logo.csv','local_llm_complete.json','cpu_ensemble_paired_metrics.json']
for name in required:
    if not (R/name).exists():raise RuntimeError('Research is not complete: '+name)
load=lambda name:json.loads((R/name).read_text())
methods=['features','tfidf','embeddings','judge','cpu_ensemble']
names={'features':'Признаки + CatBoost','tfidf':'TF-IDF + LR','embeddings':'E5 + LR','judge':'Zero-shot Qwen 3B','cpu_ensemble':'CPU-ансамбль'}
metrics={m:load(m+'_metrics.json') for m in methods}
bench=json.loads(Path('submission/benchmark.json').read_text());selection=load('final_selection.json')
baseline=json.loads(Path('results_final/baseline_metrics.json').read_text())
external=pd.read_csv('results_final/external_ood_metrics.csv')
generation=load('generation_summary.json');coverage=load('cc_coverage.json')
logo=pd.read_csv(R/'logo.csv');rob=pd.read_csv(R/'robustness_summary.csv');ood=pd.read_csv(R/'ood_metrics.csv')
cc=pd.read_csv(R/'cc_year_language.csv');audit=pd.read_csv(R/'generated_language_audit.csv')
attacks=pd.read_json(R/'attacks.jsonl',lines=True,dtype={'id':str})
attack_audit=pd.read_csv(R/'attack_quality_audit.csv')
from audit_attack_edits import audit_edits
edit_audit=audit_edits(R)
quality_metrics=pd.read_csv(R/'attack_quality_metrics.csv')
public=pd.read_parquet('data/public.parquet');preds={m:pd.read_csv(R/f'{m}_test.csv',dtype={'id':str}) for m in methods}
font='/System/Library/Fonts/Supplemental/Times New Roman.ttf';bold='/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf'
if not Path(font).exists():
    from matplotlib import font_manager
    font=font_manager.findfont('DejaVu Sans');bold=font_manager.findfont('DejaVu Sans:weight=bold')
pdfmetrics.registerFont(TTFont('Report',font));pdfmetrics.registerFont(TTFont('ReportBold',bold))
pdfmetrics.registerFontFamily('Report',normal='Report',bold='ReportBold')
from matplotlib import font_manager
font_manager.fontManager.addfont(font);font_manager.fontManager.addfont(bold)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7,2.7))
for m,color,ls in zip(methods,['#777777','#444444','#999999','#bbbbbb','#000000'],['-','--',':','-.','-']):
    d=public.merge(preds[m],on='id',validate='one_to_one');p,r,_=precision_recall_curve(d.label,d.score)
    ax.plot(r,p,label=names[m],color=color,linestyle=ls,lw=2 if m=='cpu_ensemble' else 1)
ax.set(xlabel='Полнота (recall)',ylabel='Точность (precision)',xlim=(0,1),ylim=(0,1),title='Precision-recall на фиксированном test, 823 документа')
ax.legend(fontsize=7,ncol=3,loc='lower left');fig.tight_layout();fig.savefig(F/'test_pr.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7,2.6),sharey=True)
for ax,lang in zip(axs,['en','ru']):
    d=cc[cc.lang.eq(lang)].sort_values('year')
    ax.plot(d.year,d.raw_share,'--o',color='#999999',label='Срабатывания')
    ax.errorbar(d.year,d.corrected_share,yerr=[d.corrected_share-d.ci_low,d.ci_high-d.corrected_share],fmt='o-',color='#000000',capsize=3,label='После поправки, 95% ДИ')
    ax.set(title=lang,xlabel='Год обхода',ylim=(-.02,1.02),xticks=sorted(cc.year.unique()));ax.tick_params(axis='x',rotation=35)
axs[0].set_ylabel('Доля в собранных страницах');axs[1].legend(fontsize=7,loc='upper left');fig.tight_layout();fig.savefig(F/'cc_share.png',dpi=180);plt.close(fig)

body=ParagraphStyle('Body',fontName='Report',fontSize=9.4,leading=13.3,spaceAfter=7,textColor=colors.black)
h1=ParagraphStyle('H1',parent=body,fontName='ReportBold',fontSize=18,leading=23,spaceAfter=13)
h2=ParagraphStyle('H2',parent=body,fontName='ReportBold',fontSize=11.5,leading=15,spaceBefore=6,spaceAfter=6)
small=ParagraphStyle('Small',parent=body,fontSize=8,leading=11,spaceAfter=5)
cell=ParagraphStyle('Cell',parent=body,fontSize=8,leading=10.4,spaceAfter=0)
header_cell=ParagraphStyle('HeaderCell',parent=cell,fontName='ReportBold',textColor=colors.white)
story=[];md=[];table_layout=[];paragraph_layout=[];image_layout=[]
OriginalParagraph=Paragraph
class RecordedParagraph(OriginalParagraph):
    def drawOn(self,canv,x,y,_sW=0):
        if not getattr(canv,'recording_table',False):
            paragraph_layout.append({'page':canv.getPageNumber(),'x':x,'y':y,'width':self.width,'height':self.height,'text':html.unescape(self.text.replace('<br/>','\n')),'size':self.style.fontSize,'leading':self.style.leading,'bold':self.style.fontName=='ReportBold'})
        return super().drawOn(canv,x,y,_sW)
Paragraph=RecordedParagraph
class RecordedImage(Image):
    def drawOn(self,canv,x,y,_sW=0):
        image_layout.append({'page':canv.getPageNumber(),'x':x+_sW/2,'y':y,'width':self.drawWidth,'height':self.drawHeight,'path':str(self.filename)})
        return super().drawOn(canv,x,y,_sW)
def cell_plain_text(v):
    if isinstance(v,(list,tuple)):return '\n'.join(cell_plain_text(item) for item in v)
    return v.getPlainText() if isinstance(v,OriginalParagraph) else str(v)
class RecordedTable(Table):
    def drawOn(self,canv,x,y,_sW=0):
        table_layout.append({'page':canv.getPageNumber(),'x':x,'y':y,'widths':self._colWidths,'heights':self._rowHeights,'rows':[[cell_plain_text(v) for v in row] for row in self._cellvalues]})
        canv.recording_table=True
        try:return super().drawOn(canv,x,y,_sW)
        finally:canv.recording_table=False
def text(s,style=body):
    story.append(Paragraph(html.escape(str(s)).replace('\n','<br/>'),style));md.append(str(s)+'\n')
def heading(s):
    story.append(Paragraph(html.escape(s),h2));md.append('## '+s+'\n')
def title(s):
    story.append(Paragraph(html.escape(s),h1));md.append('# '+s+'\n')
def table(headers,rows,widths=None):
    cells=[[Paragraph(html.escape(str(v)),header_cell if i==0 else cell) for v in row] for i,row in enumerate([headers]+rows)]
    t=RecordedTable(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.black),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f2f2')]),('BOX',(0,0),(-1,-1),.6,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#b0b0b0'))]))
    story.extend([t,Spacer(1,8)]);md.append('| '+' | '.join(map(str,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n')
def picture(path,w=505,h=195):
    story.append(RecordedImage(str(path),width=w,height=h));md.append(f'![Рисунок]({path.as_posix()})\n')
def page():story.append(PageBreak());md.append('\n---\n')
f=lambda x:f'{x:.3f}'

# 1
text('ЦУ × GigaChat · Бонусный проект по NLP · 13 декабря 2026',small)
title('Классификация LLM-текстов в вебе')
text('В работе сравниваются методы обнаружения текстов, сгенерированных или переписанных языковой моделью. Метка относится к происхождению текста. Его достоверность и литературное качество оцениваются отдельно.')
heading('Основной результат')
a=metrics['cpu_ensemble']
text(f"Итоговая модель объединяет символьный TF-IDF с логистической регрессией и бустинг HGB на стилевых признаках. Их веса равны 0.75 и 0.25. Обе ветви обучены на train. Ансамбль выбран по PR-AUC на validation. На отложенном test: PR-AUC {f(a['test']['pr_auc'])}, F1 {f(a['test']['f1'])}, TPR при FPR ≤ 1% {f(a['test']['tpr_at_fpr_1pct'])}.")
table(['Метод','Validation AP','Test AP','Test F1'],[[names[m],f(metrics[m]['validation']['pr_auc']),f(metrics[m]['test']['pr_auc']),f(metrics[m]['test']['f1'])] for m in methods],[195,100,100,110])
text('Обучение использует train, выбор архитектуры и порога - validation. Public-test ранее изучался и больше не является независимым слепым подтверждением; дополнительные абляции обозначены ретроспективными. Официальная таблица всей public включает train. Закрытая выборка не использовалась.')
heading('Объём исследования')
text(f"Собраны 240 генераций трёх моделей двух семейств, приняты 174; сравнены признаки, эмбеддинги и zero-shot судья; выполнены исключение генератора, перефразирование, короткие и другие жанры. Исторический срез содержит {coverage['n']} реальных страниц, {coverage['n_domains']} доменов и годы {', '.join(map(str,coverage['years']))}.")
text(f"Итоговый CPU-пайплайн обработал 4113 документов за {bench['public_seconds_including_startup']:.2f} с с учётом запуска процесса на Apple M3 Pro. Повторные предсказания sample и пограничных примеров совпали побайтово.")
heading('Область применения результатов')
text('Домены Common Crawl выбраны по частоте в public и доступности архива, без ранжирования по всему Common Crawl. Оценка относится к собранным стратам. Малый корпус, квантование LLM и сдвиг жанра ограничивают переносимость; высокое значение score не доказывает LLM-авторство.')
page()
# 2
title('1. Данные и парный корпус')
text('Public организаторов: 4113 документов, 3120 human и 993 LLM. Поля id, text, label, generator, lang, length, url. Исходные данные и официальный evaluate.py сохранены без изменения; SHA-256 public зафиксирован в DATA_CARD.md.')
text('Из public выбраны 40 human-исходников на каждом из языков ru/en длиной 700-3500 символов. Для каждого получен ответ каждой модели. Четыре режима: переписывание, тема/заголовок, продолжение начала, пересказ. На каждую комбинацию модель × язык × режим приходится 10 сырых ответов.')
rows=[]
for (g,l),d in audit.groupby(['generator','lang']):rows.append([g.split('/')[-1],l,len(d),int(d.quality_ok.sum())])
table(['Генератор','Язык','Сырые','Приняты'],rows,[290,65,75,75])
text('Qwen 1.5B и 3B выполнены в BF16 на MPS. Phi - закреплённая community-конверсия MLX 4-bit; EOS ID взяты из конфигурации исходной Microsoft-модели. Следовательно, различие генераторов смешано с различием точности весов. Ревизии, промпты, seed и backend сохранены в строках корпуса.')
text('Технический фильтр: обнаруженный язык совпадает с заданным, отношение длин к исходнику 0.3-3, генерация не остановилась по лимиту. После фильтрации: 174 LLM и 78 human, всего 252 строки. Train: 50 + 110; val: 16 + 33; test: 12 + 31. В обучение добавлены только 110 синтетических train-записей.')
heading('Контроль качества и конфаундеров')
text('Точное копирование исходника среди принятых ответов не найдено. Выборочное чтение обнаружило фактические искажения, неестественный русский язык и технический мусор. Например, Phi искажает дату и имена в биографии, Qwen может сохранять табличную структуру исходника. Принятие фильтром не означает сохранения смысла.')
c=pd.read_csv(R/'pairs_confounders.csv')
table(['Язык / класс','n','Медиана длины','Markdown / символ'],[[str(r.lang)+' / '+('LLM' if r.label else 'human'),int(r.n),int(r.median_length),f'{r.mean_markdown_density:.4f}'] for r in c.itertuples()],[160,60,130,155])
text('Темы связаны source_id, а варианты наследуют hostname-группу и split исходника. Баланс по длине и формату не идеален: confounders-only достигает test AP '+f(load('confounders_only_metrics.json')['test']['pr_auc'])+'. Поэтому приведены абляция признаков и сравнение на сопоставленной по языку/длине подвыборке.',small)
matched={m:load(m+'_test_matched.json') for m in methods}
text('Сопоставленный test (баланс классов внутри языка × интервала длины), n='+str(matched['features']['n'])+': AP '+ '; '.join(names[m]+' '+f(matched[m]['pr_auc']) for m in methods)+'. Это меняет состав и долю классов, поэтому AP нельзя напрямую сравнивать с полной test.',small)
page()
# 3
title('2. Протокол и методы')
text('Один фиксированный сплит: train 2466, validation 824, test 823. Все страницы одного hostname находятся в одном сплите. Seed 42. URL используется только для группировки; на вход классификатора поступает текст. Источники собственных генераций уже входят в public, поэтому human повторно в train не добавляется.')
text('Проверены уникальность ID, отсутствие нормализованных точных дублей и наследование групп. Дополнительный поиск по бинарным символьным 5-граммам с cosine ≥ 0.90 на окнах начала/середины/конца не нашёл кандидатов. Это лексическая проверка, а не доказательство отсутствия семантических дублей или общих тем.')
table(['Семейство','Конфигурация'],[
 ['Признаки','Длина, алфавит, повторы, предложения, строки, пунктуация, разметка и шаблонные обороты. CatBoost: 350 деревьев, depth=5, lr=0.06.'],
 ['TF-IDF','char_wb 2-4, min_df=3, max_features=300000, sublinear_tf; LR C=4, balanced. Первые 10000 символов.'],
 ['Эмбеддинги','multilingual-e5-small, замороженный энкодер; среднее нормированных head/tail окон по 512 токенов. LR C из {0.1, 1, 10}, выбор по validation AP.'],
 ['LLM-судья','Qwen2.5-3B-Instruct, локальная 4-битная MLX-конверсия закреплённых исходных весов. До 2000 символов и 512 токенов вместе с шаблоном; обрезается документ, префикс assistant сохраняется.'],
 ['CPU-ансамбль','0.75 вероятности TF-IDF + 0.25 вероятности HGB. TF-IDF: char_wb 2-4, LR C=16; HGB: 44 признака, 31 лист, 200 итераций, lr=.07, L2=2. Начало/конец текста, до 12001 символа.']],[105,400])
text('Судья не получает размеченных примеров. Score = logit(1) - logit(0), порог фиксирован 0. Это не калиброванная вероятность. Qwen 3B также входит в генераторы корпуса; проверка не является полностью независимой по семейству. Вызовы внешних API отсутствуют.')
text('Пороги обучаемых методов максимизируют F1 на validation. Метрика TPR@FPR1% рассчитывается официальным evaluate.py по ранжированию и не совпадает с рабочим порогом. Ни одна модель после test-калибровки долей CC не переобучается.')
heading('Выбор архитектуры по validation')
table(['Кандидат','Validation AP'],[['CatBoost + TF-IDF',f(selection['baseline_validation_ap'])],['HGB + TF-IDF',f(selection['transfer_validation_ap'])]],[355,150])
text('Архитектура выбрана по validation перед её оценкой на test. Однако test предыдущих вариантов уже анализировался, поэтому эту оценку следует считать ретроспективной. Закрытая выборка не использовалась.',small)
text('Короткий контекст судьи выбран из-за бесплатных вычислительных ограничений. Его результаты оценивают именно эту конфигурацию; перенос выводов на более крупные модели и длинный контекст не обоснован.',small)
page()
# 4
title('3. Сравнение качества')
heading('Обязательная таблица: вся public, n=4113')
table(['Метод','PR-AUC','TPR@FPR1%','F1'],[[names[m],f(metrics[m]['public_mixed']['pr_auc']),f(metrics[m]['public_mixed']['tpr_at_fpr_1pct']),f(metrics[m]['public_mixed']['f1'])] for m in methods],[205,100,100,100])
text('Для обучаемых методов эта таблица включает обучающие документы и завышает оценку обобщения. Параметры судьи на public не обучались, но возможное попадание страниц в предобучение проверить нельзя.',small)
heading('Отложенный test, n=823; LLM=199')
table(['Метод','PR-AUC','TPR@FPR1%','F1'],[[names[m],f(metrics[m]['test']['pr_auc']),f(metrics[m]['test']['tpr_at_fpr_1pct']),f(metrics[m]['test']['f1'])] for m in methods],[205,100,100,100])
picture(F/'test_pr.png',505,195)
text('Ансамбль дополняет лексические сигналы признаками структуры; улучшение на test относительно исследовательских бейзлайнов наблюдается, но не гарантирует выигрыш на закрытом тесте. Замороженные retrieval-эмбеддинги не оптимизировались под авторство и здесь уступили простым методам. Интервалы cluster bootstrap сохранены в *_metrics.json.',small)
j=metrics['judge']['test']
text(f"Судья в этой конфигурации почти всегда выбирает LLM: test FPR {j['fpr']:.1%}, TPR {j['tpr']:.1%}. AP {j['pr_auc']:.3f} близка к доле положительного класса {j['n_llm']/j['n']:.3f}, поэтому проблема не только в пороге. Контроли 'верни 0/1' и нативная генерация подтвердили корректность меток; промпт по test не подбирался. Вывод ограничен этой моделью, квантованием, промптом и контекстом.",small)
text('Абляция добавления корпуса: без новых пар test AP составлял 0.775 / 0.776 / 0.689 для признаков / TF-IDF / E5, после добавления - 0.780 / 0.779 / 0.676. Небольшой синтетический корпус не улучшил все методы; эффект необходимо проверить на более крупном независимом наборе.',small)
page()
# 5
title('4. Устойчивость')
text('Leave-one-generator-out: генератор исключается из train и validation; test содержит прежние human и LLM только этого генератора. Порог и смесь CPU заново выбираются без его validation-примеров. Это исключение модели, а не всего семейства. Судья переиспользует свои zero-shot оценки.')
table(['Метод','Мин. AP','Мин. TPR@1%','Макс. TPR@1%'],[[names[m],f(d.pr_auc.min()),f(d.tpr_at_fpr_1pct.min()),f(d.tpr_at_fpr_1pct.max())] for m in methods for d in [logo[logo.method.eq(m)]] if len(d)],[205,100,100,100])
text('Минимальный срез содержит '+str(int(logo.n_llm.min()))+' LLM-примеров; такой размер не даёт устойчивой оценки редких ошибок. Полная таблица по генераторам приложена в logo.csv.',small)
heading('Перефразирование и редактирование human')
text(f'Выбраны {len(attacks)} test-исходников (до 10 на язык × исходный класс). Каждому ответу модели присвоена метка label=1; для минимальных human-правок это условная трактовка. Переписанные тексты не входят в обучение. Лимит 1024 токена достигнут в {attacks.hit_token_limit.mean():.1%} ответов.')
near_human=edit_audit[edit_audit['mode'].eq('edited_human')].near_copy
text(f'Контроль языка, отношения длин 0.3-3 и отсутствия обрезания прошли {int(attack_audit.quality_ok.sum())} из {len(attack_audit)} ответов. У {int(near_human.sum())} из {len(near_human)} human-редакций символьное сходство ≥0.95: это пограничные случаи. Ниже сравниваются одинаковые технически прошедшие пары; все попытки и разбиения сохранены в CSV. Сохранение фактов не гарантируется.',small)
rows=[]
for m in methods:
    d=quality_metrics[quality_metrics.method.eq(m)&quality_metrics.scope.eq('technical_pass')]
    p=d[d['mode'].eq('paraphrased_llm')].iloc[0];h=d[d['mode'].eq('edited_human')].iloc[0]
    rows.append([names[m],f(p.original_positive_rate),f(p.modified_positive_rate),f(h.modified_positive_rate)])
table(['Метод','Исходный LLM TPR','Перефраз. TPR','Доля 1, ред. human'],rows,[175,110,110,110])
text(f'Технически прошедшие: {int(p.n)} перефразирований LLM и {int(h.n)} human-редакций. Итоги всех попыток: robustness_summary.csv; обе версии сравнения: attack_quality_metrics.csv.',small)
all_cpu=load('cpu_ensemble_paraphrased_llm_paired.json')
text(f"На всех {all_cpu['n']} LLM-парах ансамбль: {all_cpu['original_positive_rate']:.0%} → {all_cpu['modified_positive_rate']:.0%}; результат после технического фильтра приведён отдельно. Выборочное чтение выявило искажение имени «Спринг Гроув» в «Spring Group» и обрезанный список остановок. Это не всегда семантически эквивалентные атаки; примеры — attack_manual_review.json.",small)
heading('Короткие тексты и новые пары')
rows=[]
for m in methods:
    short=metrics[m]['test']['by_length']['<1k'];pair=load(m+'_paired_metrics.json')
    rows.append([names[m],f(short['pr_auc']),f(short['f1']),f(pair['pr_auc'])])
table(['Метод','AP, <1000','F1, <1000','AP, пары test'],rows,[205,100,100,100])
text('Короткий test: 333 документа, всего 16 LLM. Парный test: 43 документа из 12 источников, 31 LLM; доля классов отличается от public, поэтому AP напрямую несопоставим.',small)
page()
# 6
title('5. Исторический Common Crawl')
text(f"Сохранены {coverage['n']} WARC-страниц, {coverage['n_domains']} доменов, языки {', '.join(coverage['languages'])}. Первоначально выбраны десять частых доменов public; из-за ошибок архива добавлены пять следующих частых доменов. Основной отбор: средний crawl года и случайные страницы индекса. Резервный: последний crawl и первая страница индекса. Дополнительно использованы случайные CDXJ-блоки прямого файлового индекса. Для части доменов 2024/2026 добавлен отбор основного hostname без поддоменов. Доступность архива влияет на состав выборки; она не представляет весь Common Crawl.")
text('Текст извлечён trafilatura, минимум 100 символов, язык определён langdetect. Сохранены crawl, URL, timestamp, WARC-путь, byte range и SHA-256 текста. Повторы удалены по тексту внутри года. Ошибки 4xx/5xx и недоступные страты не заменялись нулями. Год означает время обхода, не дату публикации.')
text('Дополнение по заранее записанному протоколу: 86 новых страниц 2024/2026, без повторов прежнего корпуса. Квота 30 на домен, не более 40 WARC-попыток; сбор не зависел от score. RU-2024 вырос с 10 до 36 страниц. Доступными оказались mybook.ru и cyberforum.ru, поэтому дисбаланс доменов сохраняется.',small)
text('Поправка: p = clip((q - FPR) / (TPR - FPR), 0, 1). FPR/TPR итогового ансамбля оценены на test отдельно по языкам. Доверительный интервал: 1000 кластерных bootstrap-повторов, расширение границами Wilson с поправкой Bonferroni для q/FPR/TPR. Неопределённость переноса ошибок между доменами/годами в интервал не входит.')
calibration=metrics['cpu_ensemble']['test']['by_lang']
text('Калибровка FPR / TPR: '+ '; '.join(f"{lang}: {calibration[lang]['fpr']:.1%} / {calibration[lang]['tpr']:.1%}" for lang in ['en','ru'])+'. Заметная разница языков делает наивное объединение некорректным.',small)
picture(F/'cc_share.png',505,190)
text('На рисунке объединены только реально собранные страницы; веса пропорциональны числу документов, квоты неодинаковы. В pooled bootstrap единица пересэмплирования страниц - домен. Таблица cc_share.csv содержит отдельные реальные year × lang × domain страты.',small)
rows=[]
for r in cc.itertuples():rows.append([r.year,r.lang,r.n_docs,f(r.raw_share),f(r.corrected_share),f'{r.ci_low:.2f}-{r.ci_high:.2f}'])
table(['Год','Язык','n','Сырой q','После поправки','95% ДИ'],rows,[55,50,45,95,130,130])
pre=cc[cc.year.lt(2022)]
text('Проверка на данных до 2022 года:  '+('точечные скорректированные оценки равны нулю или близки к нему, но интервалы широкие.' if pre.corrected_share.max()<=.05 else 'встречаются ненулевые скорректированные оценки. Это указывает на ложные срабатывания и непереносимость калибровки; трактовать их как реальное LLM-авторство нельзя.')+' Эти данные не подтверждают надёжный тренд доли LLM во всём вебе.',small)
page()
# 7
title('6. Ошибки и перенос жанра')
text('Интерпретации ниже - гипотезы о причинах ошибок на размеченных организаторами текстах, а не доказанная причинность отдельных признаков.')
cases=[('features','9e1b07cacf3d2ad9','FP','Новость с рекламной вставкой и шаблонными переходами. Формальная структура и SEO-обороты встречаются у human.'),('features','be271b06b5905951','FN','Китайский обзор фотофильтра, 602 символа. Короткий текст и слабо представленный язык ограничивают стилевые признаки.'),('tfidf','56391b31329259b0','FP','Русская инструкция с повторённым заголовком и нумерованными способами. Лексические шаблоны не уникальны для генераций.'),('tfidf','cec057fe78e65aea','FN','Китайская форумная дискуссия с именами, датами и цитатами. Нестандартный язык и формат отличаются от длинных LLM-статей.'),('embeddings','5a1e152851298fae','FP','Связная английская новость с цитатами. Семантическая близость к обучающим LLM-текстам может смешиваться с происхождением.'),('embeddings','b09260327be23ee4','FN','Каталог программных пакетов с тегами и числом загрузок. Содержание и навигация доминируют над сигналом авторства.')]
for m,identity,kind,note in cases:text(f'{names[m]} · {kind} · {identity}: {note}',small)
final_errors=pd.read_csv(R/'cpu_ensemble_errors.csv')
for kind in ['false_positive','false_negative']:
    example=final_errors[final_errors.error_type.eq(kind)].iloc[0]
    text(f"Финальный ансамбль · {kind} · {example.id}: {' '.join(str(example.excerpt).split())[:180]}… Полный текст и score сохранены в cpu_ensemble_errors.csv.",small)
heading('Тексты других жанров, опубликованные до 2022 года')
text('102 текста: вопросы Stack Exchange, включая код, и научные аннотации arXiv. Даты создания и последнего изменения до 2022 года. Метка human основана на времени, а не проверке автора; измеряется FPR, не полнота.')
rows=[]
for genre in ['qa','code_qa','scientific']:
    row=[{'qa':'Q&A','code_qa':'Q&A с кодом','scientific':'Научные аннотации'}[genre]]
    for m in methods:
        d=ood[ood.method.eq(m)&ood.genre.eq(genre)]
        row.append(f(np.average(d.false_positive_rate,weights=d.n)) if len(d) else '-')
    rows.append(row)
table(['Жанр','Признаки','TF-IDF','E5','Судья','Ансамбль'],rows,[105,80,80,80,80,80])
text('Высокий FPR вне веб-распределения показывает, что стиль научного или технического текста может ошибочно восприниматься как LLM. Срез кода мал (6 записей); его результаты нельзя обобщать на программный код вообще. Подробные предсказания и примеры ошибок всех методов включены в CSV.',small)
heading('Практический вывод')
cc_predictions=pd.read_csv(R/'cc_share.document_predictions.csv')
historical=cc_predictions[cc_predictions.domain.eq('softsearch.ru') & cc_predictions.year.eq(2018)]
text(f'Исторический контроль softsearch.ru, 2018: {int(historical.pred.sum())} срабатываний из {len(historical)}. В текстах видны каталоги программ, короткие рекламные описания и блоки навигации. Поправка по общей test-калибровке не гарантирует устранения доменного смещения.',small)
text('До 2022 года: 14/200 EN и 24/94 RU срабатываний. Медиана длины CC / human-test: EN 2023 / 874, RU 3301 / 1440 символов. FPR сильно зависит от домена: softsearch 86.7%, mybook 30%, cyberforum 2.6%. Эти различия показывают сдвиг распределения, но не устанавливают влияние длины на ошибку. Оценки обеих ветвей модели и страты длины сохранены в results_revision/historical_*. Исторические оценки рассчитаны с исходным рабочим порогом.',small)
text('Нулевая доля после вычитания FPR и clipping не подтверждает правильность детектора. Для исторических долей нужна независимая доменная калибровка; высокая оценка отдельного текста не доказывает LLM-авторство.',small)
page()
# 8
title('7. Сравнение ансамблей и внешние пары')
text('Оба ансамбля обучены на 2466 public-документах и 110 синтетических train-ответах. Разбиение по hostname одинаково для обоих вариантов. Конфигурация TF-IDF/HGB взята из предварительного эксперимента и обучена заново. В таблице приведены результаты на общем разбиении.')
table(['Архитектура','Val AP','Test AP','Test F1'],[
 ['CatBoost + TF-IDF',f(baseline['validation']['pr_auc']),f(baseline['test']['pr_auc']),f(baseline['test']['f1'])],
 ['HGB + TF-IDF, итог',f(a['validation']['pr_auc']),f(a['test']['pr_auc']),f(a['test']['f1'])]],[205,100,100,100])
text('В предварительном эксперименте зафиксированы C=16, 31 лист HGB и веса 0.75/0.25. При общем разбиении этот ансамбль получил более высокую PR-AUC на validation. Рабочий порог выбран по максимуму validation F1. Для сохранённых весов рассчитаны метрики на public, test, парных и внешних данных, атаках и Common Crawl. После оценки веса не менялись.')
heading('Дополнительные внешние пары: английский язык')
text('Для дополнительной проверки использованы ELI5, PubMedQA и CodeSearchNet. На жанр: восемь исходников и восемь переписываний Qwen2.5-0.5B. Эти 48 текстов не используются ни в обучении, ни в выборе модели или порога; проверено отсутствие нормализованных точных совпадений с public.')
table(['Жанр','n','AP','F1','FPR','TPR'],[[{'code':'Код и описание','forum_qa':'Q&A','science':'Научные тексты'}[r.domain],r.n,f(r.pr_auc),f(r.f1),f(r.fpr),f(r.tpr)] for r in external.itertuples()],[155,50,75,75,75,75])
text('Для кода хорошее ранжирование не означает хороший рабочий порог: при фиксированном пороге пропускается большинство переписываний. По восемь источников на жанр недостаточно для точных оценок. Метка human следует происхождению исторических benchmark-корпусов; факты в LLM-переписываниях не верифицированы. Возможное пересечение с предобучением LLM неизвестно.')
text('Источники: huggingface.co/datasets/sentence-transformers/eli5; huggingface.co/datasets/qiaojin/PubMedQA; huggingface.co/datasets/sentence-transformers/codesearchnet. Снимки исходных строк, промпты, ревизии, seed и ответы находятся в data/external_ood/. Метрики пересчитаны refresh_final.py с итоговыми весами.',small)
page()
# 9
title('8. Дополнительные контрольные эксперименты')
text('Перед контрольными экспериментами сохранены SHA-256 модели, порог 0.535445206513 и план в results_revision/protocol.json. Финальные веса и порог оставлены без изменений. Варианты абляции используют одинаковые группы, гиперпараметры и seed=42. Их рабочие пороги выбраны по validation F1.')
ab=pd.read_csv('results_revision/augmentation_ablation.csv')
abnames={'public_only':'Без синтетики','filtered_110_existing':'110 отфильтрованных, итог','filtered_balanced_generator_language':'Баланс генератор × язык','raw_mass_matched':'153 сырых, суммарный вес 110'}
table(['Состав train','Val AP','Test AP','Test F1'],[[abnames[n],f(d[d.split.eq('val')].iloc[0].pr_auc),f(d[d.split.eq('test')].iloc[0].pr_auc),f(d[d.split.eq('test')].iloc[0].f1)] for n,d in ab.groupby('variant',sort=False)],[265,80,80,80])
text('Взвешивание уравнивает шесть ячеек генератор × язык, сохраняя суммарный вес синтетики 110; public имеет вес 1. Добавление фильтрованного корпуса: ΔAP +0.0121, 95% парный bootstrap по hostname [0.0030; 0.0223]. Это условный интервал на уже изученном public-test, без поправки на историю разработки. Баланс не улучшил AP. Различие Phi/Qwen всё ещё смешано с 4-bit/BF16; эффект квантования отдельно не измерен. Контроль сырых ответов не полностью отделяет фильтрацию от разнообразия и class_weight.',small)
heading('Новые внешние исходники при замороженной модели')
new=pd.read_csv('results_revision/external_new_metrics.csv');na=json.loads(Path('results_revision/external_new_audit.json').read_text())
text(f"Собраны {na['n_human']} новых Stack Exchange вопросов, каждый переписан Qwen2.5-3B MLX 4-bit. Создание и последнее изменение human до 2022 года. Исключены совпадения URL/нормализованного текста с public и прежним OOD, близкие char-5gram тексты (cosine ≥0.9). Hostname и предобучение могут пересекаться. Тексты и прогнозы не использовались для настройки.")
new=new[new.scope.eq('all_attempts')&~new.lang.eq('all')]
gn={'qa':'Q&A','code_qa':'Q&A с кодом','science_qa':'Научные Q&A'}
table(['Язык / жанр','Пар','AP','F1','FPR','TPR'],[[r.lang+' / '+gn[r.genre],r.n_sources,f(r.pr_auc),f(r.f1),f(r.fpr),f(r.tpr)] for r in new.itertuples()],[180,45,70,70,70,70])
text(f"Технический фильтр прошли {na['n_technical_pass_pairs']} из {na['n_human']} пар. Все попытки и прошедшие пары с 95% интервалами bootstrap по исходникам - external_new_metrics.csv. Метки human основаны на датах; RU-научная ячейка отсутствует, научные вопросы не заменяют аннотации. Генератор знакомый: проверяются новые тексты/жанры, не новый генератор.",small)
text('В отдельных переписываниях найдены смысловые изменения: english-6581 перепутаны суффиксы -ic/-ical, ru.stackoverflow-665642 добавлен CSS-блок ::after, rus-436348 опущен вопрос об общем правиле. Технические фильтры такие ошибки не исключают. Примеры и способ проверки описаны в external_generation_audit.json/.csv.',small)
page()
# 10
title('9. Воспроизводимость и ограничения')
heading('Запуск для организаторов')
text('Python 3.11-3.13, CPU, рекомендуется 4 ГБ свободной RAM. GPU и сеть при разметке не нужны. Проверено на Python 3.13.2, macOS ARM64. Зависимости перечислены в requirements.txt, веса находятся в submission/model.joblib внутри архива.')
text('python -m pip install -r requirements.txt\npython predict.py --input input.jsonl --output predictions.csv',small)
text('Код, данные, результаты экспериментов и веса включены в ZIP. Ссылка на скачивание весов с Google Drive, контрольная сумма SHA-256 и команды запуска приведены в README.md.',small)
text('Вход JSONL: строковые id и text. Выход CSV: id,score,pred, ровно одна строка на ID. Score ансамбля - смесь двух вероятностных выходов; она не является откалиброванной вероятностью авторства. Порог хранится в артефакте. Потоковая обработка по 32 документа; обе ветви итоговой модели видят начало и конец длинного текста, до 12001 символа с разделителем.')
text(f"Проверено: public за {bench['public_seconds_including_startup']:.2f} с; два реальных запуска на 3000 документах: {bench['benchmark_3000_seconds'][0]:.2f} и {bench['benchmark_3000_seconds'][1]:.2f} с, CSV совпали. Проверены пустой текст, Unicode, 650000 символов, уникальность ID и сохранение прежнего CSV при ошибке. Это распределение длин public, не 3000 максимальных текстов.")
resources=json.loads(Path('submission/resource_profile.json').read_text())
text(f"Отдельный замер ресурсов на 3000 public-документах: {resources['seconds_including_startup']:.2f} с и {resources['peak_rss_mib']:.0f} МиБ пиковой памяти процесса разметки. Предсказания совпали с сохранёнными. Команда повторного замера: python profile_resources.py.",small)
heading('Файлы проекта')
table(['Артефакт','Содержимое'],[
 ['results_v2/local_mps/','Метрики, конфигурации и ревизии; сырые генерации, парный корпус, LOGO, атаки, OOD, CC-предсказания и диагностика.'],
 ['results/split.csv','Фиксированные hostname-группы и train/validation/test для каждого public ID.'],
 ['submission/','Финальные веса, sample/public predictions, benchmark.json; public-метрики включают train.'],
 ['DATA_CARD.md; README.md','Источники, лицензии и ограничения данных; команды воспроизведения и получения разметки.'],
 ['cc_share.csv','Обязательные year, lang, domain, n_docs, raw_share, corrected_share, ci_low, ci_high.'],
 ['NLP_final_Colab_Kaggle.ipynb','Готовая CPU-разметка, тесты и отдельные необязательные CUDA-эксперименты.'],
 ['results_final/','Выбор архитектуры, дополнительный OOD, новые LOGO-folds; прежняя смесь явно помечена baseline.']],[150,355])
heading('Ограничения исследования')
text('Собственный обучающий корпус невелик и построен на public-исходниках. Фильтры принимают разное число ответов разных генераторов и не проверяют сохранение фактов. Разделение по hostname не исключает тематических и семантических повторов. Результаты LLM-судьи относятся к небольшой квантованной модели с коротким контекстом.')
text('Выборка Common Crawl зависит от доступности архива. Ошибки, измеренные на public, могут иначе распределяться по доменам и годам. Поэтому скорректированные доли нельзя переносить на весь веб. Запуск проверен на macOS, но не на Linux и машине организаторов.')

def footer(c,doc):
    c.setFont('Report',8);c.setFillColor(colors.HexColor('#66717b'))
    c.drawString(43,25,'ЦУ × GigaChat | Классификация LLM-текстов');c.drawRightString(A4[0]-43,25,str(doc.page))
path=O/'neuroslop-report.pdf'
SimpleDocTemplate(str(path),pagesize=A4,leftMargin=43,rightMargin=43,topMargin=36,bottomMargin=40,title='Классификация LLM-текстов в вебе',author='Мария Чурилова').build(story,onFirstPage=footer,onLaterPages=footer)
count=len(PdfReader(path).pages)
assert count<=10,f'Report too long: {count} pages'
Path('REPORT_FINAL.md').write_text('\n'.join(md))
print('Report generated:',path,'pages:',count)

Path('output/report_build/table_layout.json').write_text(json.dumps(table_layout,ensure_ascii=False,indent=2))

Path('output/report_build/layout.json').write_text(json.dumps({'width':A4[0],'height':A4[1],'pages':count,'paragraphs':paragraph_layout,'tables':table_layout,'images':image_layout},ensure_ascii=False,indent=2))
