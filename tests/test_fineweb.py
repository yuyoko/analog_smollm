import unittest
from prepare_fineweb import document_key,split_for,pack_documents

class Tokenizer:
    bos_token_id=1
    eos_token_id=2
    def encode(self,text,add_special_tokens=False):return [3+ord(c)%100 for c in text]

class FineWebTests(unittest.TestCase):
    def rows(self):
        for i in range(10000):
            row={'id':str(i),'text':f'Educational document number {i}. Some content for packing.'}
            yield row;yield dict(row)
    def test_split_before_packing_disjoint_and_exact_shapes(self):
        targets={'train':(3,16),'eval':(2,16),'validation':(2,8)}
        blocks,docs,dups=pack_documents(self.rows(),Tokenizer(),targets)
        self.assertGreater(dups,0)
        for name,(count,length) in targets.items():
            self.assertEqual(len(blocks[name]),count)
            self.assertTrue(all(len(row)==length and row[0]==1 for row in blocks[name]))
        keys={name:{d['sha256'] for d in rows} for name,rows in docs.items()}
        self.assertFalse(keys['train']&keys['eval'])
        self.assertFalse(keys['train']&keys['validation'])
        self.assertFalse(keys['eval']&keys['validation'])
        for name,values in keys.items():self.assertTrue(all(split_for(key,42)==name for key in values))
    def test_deterministic_and_test_independent_of_train_budget(self):
        a=pack_documents(self.rows(),Tokenizer(),{'train':(3,16),'eval':(2,16),'validation':(2,8)})[0]
        b=pack_documents(self.rows(),Tokenizer(),{'train':(6,16),'eval':(2,16),'validation':(2,8)})[0]
        self.assertEqual(a['eval'],b['eval']);self.assertEqual(a['validation'],b['validation'])
        self.assertEqual(a['train'],b['train'][:3])
    def test_normalized_duplicate_hash(self):
        self.assertEqual(document_key('a  b\nc'),document_key('a b c'))
    def test_incomplete_source_fails(self):
        with self.assertRaises(RuntimeError):pack_documents([],Tokenizer(),{'train':(1,8),'eval':(1,8),'validation':(1,8)})

if __name__=='__main__':unittest.main()
