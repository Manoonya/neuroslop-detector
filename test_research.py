import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from cc_share import corrected, estimate, cluster_sample
from research import augmented
from prompting import bounded_chat_tokens

class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return '[user]'+messages[0]['content']+'[assistant]'
    def encode(self,text,**kwargs):return [ord(c) for c in text]
    def decode(self,tokens,**kwargs):return ''.join(map(chr,tokens))

class ResearchChecks(unittest.TestCase):
    def test_long_document_retains_answer_instruction_and_assistant_prefix(self):
        tokenizer=CharacterTokenizer()
        prompt='Return 0 or 1. <DOCUMENT>'+('длинный текст '*1000)+'</DOCUMENT> Class:'
        tokens=bounded_chat_tokens(tokenizer,prompt,120)
        decoded=tokenizer.decode(tokens)
        self.assertLessEqual(len(tokens),120)
        self.assertIn('Return 0 or 1.',decoded)
        self.assertTrue(decoded.endswith('</DOCUMENT> Class:[assistant]'))

    def test_short_prompt_is_not_modified(self):
        tokenizer=CharacterTokenizer();prompt='Return 0 or 1. <DOCUMENT>Hi</DOCUMENT>'
        self.assertEqual(tokenizer.decode(bounded_chat_tokens(tokenizer,prompt,120)),
                         tokenizer.apply_chat_template([{'content':prompt}]))

    def test_missing_pairs_cannot_silently_change_experiment(self):
        with self.assertRaises(FileNotFoundError):
            augmented(pd.DataFrame(),'/nonexistent-neuroslop-corpus.parquet')

    def test_known_prevalence_and_bounds(self):
        # q = p*TPR+(1-p)*FPR, with p=.25, TPR=.8 and FPR=.1.
        self.assertAlmostEqual(corrected(.275,.1,.8),.25)
        self.assertEqual(corrected(.01,.1,.8),0)
        self.assertEqual(corrected(.99,.1,.8),1)
        with self.assertRaises(ValueError):corrected(.2,.3,.2)

    def test_bootstrap_perfect_detector(self):
        cal=pd.DataFrame({'id':[str(i) for i in range(40)],'label':[0]*20+[1]*20,
                          'pred':[0]*20+[1]*20,'lang':'en'})
        docs=pd.DataFrame({'id':[str(i) for i in range(100)],'pred':[0]*75+[1]*25,
                           'lang':'en','year':2024,'domain':'test.invalid'})
        result,details=estimate(docs,cal,n_boot=100,seed=42)
        self.assertAlmostEqual(result.corrected_share.iloc[0],.25)
        self.assertLessEqual(result.ci_low.iloc[0],.25)
        self.assertGreaterEqual(result.ci_high.iloc[0],.25)
        self.assertEqual(details[0]['unidentified_bootstrap'],0)
        zero,_=estimate(docs.assign(pred=0),cal,n_boot=100,seed=42)
        self.assertGreater(zero.ci_high.iloc[0],0)
        with self.assertRaises(ValueError):estimate(docs.assign(lang='ru'),cal,n_boot=100)

    def test_pooled_domains_are_bootstrapped_as_clusters(self):
        cal=pd.DataFrame({'id':[str(i) for i in range(40)],'label':[0]*20+[1]*20,
                          'pred':[0]*20+[1]*20,'lang':'en'})
        docs=pd.DataFrame({'id':[str(i) for i in range(100)],'pred':[0]*50+[1]*50,
                          'group_id':['site-a']*50+['site-b']*50,
                          'url':['https://example/'+str(i) for i in range(100)],
                          'lang':'en','year':2024,'domain':'all_sampled_domains'})
        with patch('cc_share.cluster_sample',wraps=cluster_sample) as sampled:
            result,_=estimate(docs,cal,n_boot=100,seed=42)
        document_calls=[c for c in sampled.call_args_list if c.args[0] is not cal and 'url' in c.args[0]]
        self.assertEqual(len(document_calls),100)
        self.assertTrue(all(c.args[2]=='group_id' for c in document_calls))
        self.assertEqual(result.ci_low.iloc[0],0)
        self.assertEqual(result.ci_high.iloc[0],1)

if __name__=='__main__':unittest.main()
