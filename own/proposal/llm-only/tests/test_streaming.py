import copy
import sys
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/"src"))
from streaming import StreamedBlock

class TestStreaming(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),"CUDA is needed for the streamed backend test")
    @torch.inference_mode()
    def test_greedy_decoding_matches_resident_decoder(self):
        torch.manual_seed(20261203)
        config=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=128,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
            pad_token_id=0,eos_token_id=127)
        model=Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        reference=copy.deepcopy(model).cuda()
        for i,block in enumerate(model.model.layers):
            model.model.layers[i]=StreamedBlock(block,i,token_budget=8)
        ids=torch.tensor([[0,0,8,4,9,3],[6,3,5,2,8,1],[0,2,4,6,8,1]])
        mask=ids.ne(0).long()
        opts=dict(max_new_tokens=4,do_sample=False,use_model_defaults=False)
        expected=reference.generate(ids.cuda(),attention_mask=mask.cuda(),**opts).cpu()
        actual=model.generate(ids,attention_mask=mask,**opts)
        self.assertTrue(torch.equal(expected,actual))
