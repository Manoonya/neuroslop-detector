"""Text-only features. No URL, language metadata, generator or labels are used."""
import re, math, zlib
from collections import Counter
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
MAX_CHARS=12000

def crop(text,limit=MAX_CHARS):
 return text if len(text)<=limit else text[:limit//2]+'\n'+text[-limit//2:]

FEATURE_NAMES=['log_chars','log_words','log_lines','mean_word','std_word','unique_word_ratio','hapax_ratio','mean_sentence_words','std_sentence_words','mean_line','std_line','blank_line_ratio','duplicate_line_ratio','compression_ratio','char_entropy','uppercase_ratio','digit_ratio','space_ratio','cyrillic_ratio','latin_ratio','non_ascii_ratio','punct_ratio','short_line_ratio','bullet_line_ratio','heading_line_ratio','url_density','html_density','type_bigram_ratio','repeated_trigram_ratio','terminal_period_ratio','colon','semicolon','exclamation','question','comma','parenthesis','square_bracket','asterisk','hash','dash','quote','newline','pipe','tab']
class StyleFeatures(BaseEstimator,TransformerMixin):
 def fit(self,X,y=None):return self
 def transform(self,X):return np.asarray([style(t) for t in X],dtype=np.float32)
 def get_feature_names_out(self,input_features=None):return np.asarray(FEATURE_NAMES)
def style(text):
 t=crop(text);n=max(1,len(t));words=re.findall(r'\b\w+\b',t.lower());w=max(1,len(words));wc=Counter(words);lens=[len(x) for x in words] or [0]
 lines=t.splitlines() or [''];nonempty=[x.strip() for x in lines if x.strip()];nl=max(1,len(nonempty));ll=[len(x) for x in lines]
 sl=[len(x.split()) for x in re.split(r'[.!?。！？]+',t) if x.strip()] or [0];cc=Counter(t)
 tri=list(zip(words,words[1:],words[2:]));bi=list(zip(words,words[1:]));freq=lambda s:sum(t.count(c) for c in s)/n
 r=[math.log1p(len(t)),math.log1p(len(words)),math.log1p(len(lines)),np.mean(lens),np.std(lens),len(wc)/w,sum(v==1 for v in wc.values())/w,np.mean(sl),np.std(sl),np.mean(ll),np.std(ll),sum(not x.strip() for x in lines)/len(lines),1-len(set(nonempty))/nl,len(zlib.compress(t.encode()))/max(1,len(t.encode())),-sum(v/n*math.log2(v/n) for v in cc.values()),sum(c.isupper() for c in t)/n,sum(c.isdigit() for c in t)/n,sum(c.isspace() for c in t)/n,len(re.findall('[а-яА-ЯёЁ]',t))/n,len(re.findall('[a-zA-Z]',t))/n,sum(ord(c)>127 for c in t)/n,len(re.findall(r'[^\w\s]',t))/n,sum(len(x)<40 for x in nonempty)/nl,sum(bool(re.match(r'^\s*(?:[-*•]|\d+[.)])\s',x)) for x in lines)/len(lines),sum(bool(re.match(r'^\s*#{1,6}\s',x)) for x in lines)/len(lines),len(re.findall(r'https?://|www\.',t))/w,len(re.findall(r'<[^>]+>',t))/w,len(set(bi))/max(1,len(bi)),1-len(set(tri))/max(1,len(tri)),sum(x.endswith(('.', '!', '?')) for x in nonempty)/nl]
 r += [freq(s) for s in [':',';','!','?',',','()','[]','*','#','-–—','\"\'«»','\n','|','\t']]
 return r
