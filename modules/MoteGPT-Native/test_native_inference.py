"""CPU-only, source-only regression of maintained inference contracts."""
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from model import ModelConfig, Nano1M as HistoricalNano
from v2.incremental import RequestKV as HistoricalRequest
from native_inference import Nano1M, RequestKV, RingRequestKV, Slot, V2Inference


class TinyV2(nn.Module):
    """Same block equations and geometry rules; no tokenizer/checkpoint assets."""
    def __init__(self):
        super().__init__()
        self.base = HistoricalNano(ModelConfig(vocab_size=37, d_model=24, n_layer=14,
            n_head=4, n_kv_head=2, head_dim=6, d_ff=48, max_seq_len=64, smear=True))
        self.gate = nn.Linear(24, 1)
        self.mem = nn.Embedding(71, 8)
        self.read = nn.Linear(8, 24)
        self.fp8, self.extended, self.memory, self.moe = False, None, True, False
        self.window = 4

    def _experts(self, x, valid):
        return x, x.new_zeros(())

    def head(self, x):
        return F.linear(x, self.base.embed.weight)


class NativeInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(173)

    def test_nano_prefill_projection_and_compact_embedding(self):
        cfg = ModelConfig(vocab_size=101, d_model=32, n_layer=2, n_head=4, n_kv_head=2,
                          head_dim=8, d_ff=64, max_seq_len=32, smear=True, logit_softcap=3)
        reference, net = HistoricalNano(cfg).eval(), Nano1M(cfg).eval()
        net.load_state_dict(reference.state_dict(), strict=True)
        ids = torch.randint(0, cfg.vocab_size, (2, 19))
        cache = net.new_cache()
        with torch.no_grad():
            full = reference(ids)[0]
            direct = net.last_logits(ids)
            cached = net.last_logits(ids, cache)
            torch.testing.assert_close(full[:, -1:], direct, rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(direct, cached, rtol=0, atol=0)
            prev = cache["prev_emb"]
            self.assertEqual(prev.untyped_storage().nbytes(), prev.numel()*prev.element_size())
            for position in range(19, 26):
                token = torch.randint(0, cfg.vocab_size, (2, 1))
                ids = torch.cat((ids, token), 1)
                cached = net.last_logits(token, cache, position)
                torch.testing.assert_close(reference(ids)[0][:, -1:], cached, rtol=2e-5, atol=2e-6)
            with self.assertRaises(ValueError):
                net.last_logits(token, cache, 18)
            with self.assertRaises(ValueError):
                net.last_logits(token, cache, 0)
            with self.assertRaises(ValueError):
                Nano1M(cfg).eval().last_logits(token, cache, 26)

    def test_train_uncached_and_explicit_cache_mode(self):
        net = Nano1M(ModelConfig(vocab_size=37,d_model=24,n_layer=2,n_head=4,
                                  n_kv_head=2,head_dim=6,d_ff=48,max_seq_len=16))
        ids = torch.randint(0, 37, (1, 8))
        _, loss = net(ids, ids)
        loss.backward()
        self.assertTrue(torch.isfinite(net.embed.weight.grad).all())
        with self.assertRaises(RuntimeError):
            net.last_logits(ids)
        net.eval()
        with self.assertRaises(RuntimeError):
            net(ids, cache=net.new_cache())
        with torch.no_grad():
            with self.assertRaises(ValueError):
                net(ids, ids, cache=net.new_cache())

    def test_nano_partial_failure_releases_cache(self):
        net = Nano1M(ModelConfig(vocab_size=37,d_model=24,n_layer=2,n_head=4,
                                  n_kv_head=2,head_dim=6,d_ff=48,max_seq_len=16)).eval()
        ids = torch.randint(0,37,(1,8))
        cache=net.new_cache()
        with torch.no_grad():
            with patch.object(net.blocks[1], "forward", side_effect=RuntimeError("controlled failure")):
                with self.assertRaisesRegex(RuntimeError,"controlled failure"):
                    net.last_logits(ids,cache)
            self.assertTrue(all(layer["k"] is None and layer["v"] is None for layer in cache["layers"]))
            self.assertIsNone(cache["prev_emb"])
            net.last_logits(ids,cache)
            self.assertTrue(any(layer["k"] is not None for layer in cache["layers"]))
            net.clear_cache(cache)
            self.assertTrue(all(layer["k"] is None for layer in cache["layers"]))

    def test_cache_refuses_same_dtype_weight_and_config_changes(self):
        net=Nano1M(ModelConfig(vocab_size=37,d_model=24,n_layer=2,n_head=4,
                                  n_kv_head=2,head_dim=6,d_ff=48,max_seq_len=16)).eval()
        ids=torch.tensor([[2,3,4]])
        token=torch.tensor([[5]])
        with torch.no_grad():
            cache=net.new_cache()
            net.last_logits(ids,cache)
            net.blocks[0].attn.k_proj.weight.add_(0.1)
            with self.assertRaisesRegex(ValueError,"weights, configuration"):
                net.last_logits(token,cache,3)
            self.assertTrue(all(layer["k"] is None for layer in cache["layers"]))
            net.last_logits(ids,cache)
            net.load_state_dict(net.state_dict(),strict=True)
            with self.assertRaisesRegex(ValueError,"weights, configuration"):
                net.last_logits(token,cache,3)
            net.last_logits(ids,cache)
            net.cfg.logit_softcap=3.0
            with self.assertRaisesRegex(ValueError,"weights, configuration"):
                net.last_logits(token,cache,3)
            m=TinyV2().eval()
            request=RingRequestKV(m,2,10)
            request.step(ids)
            m.gate.weight.add_(0.1)
            with self.assertRaisesRegex(ValueError,"weights, configuration"):
                request.step(token)
            self.assertTrue(request.closed)
            self.assertEqual(request.permanent_cache_bytes,0)
            request=RequestKV(m,2,10)
            request.step(ids)
            m.window=3
            with self.assertRaisesRegex(ValueError,"weights, configuration"):
                request.step(token)
            self.assertTrue(request.closed)

    def test_rollover_sampling_parity(self):
        net = Nano1M(ModelConfig(vocab_size=31,d_model=24,n_layer=2,n_head=4,
                    n_kv_head=2,head_dim=6,d_ff=48,max_seq_len=12,smear=True)).eval()
        ids = torch.randint(0,31,(1,10))
        torch.manual_seed(8)
        uncached = net.generate(ids, max_new_tokens=8, eos_id=-1, top_k=1)
        torch.manual_seed(8)
        cached = net.generate(ids, max_new_tokens=8, eos_id=-1, top_k=1, use_cache=True)
        self.assertEqual(cached.size(1), 18)
        torch.testing.assert_close(uncached,cached,atol=0,rtol=0)

    def test_ring_slot_invalid_write_preserves_cursor(self):
        x = torch.arange(14, dtype=torch.float32).reshape(1,1,14,1)
        with torch.no_grad():
            s = Slot(x,x,6,True)
            s.write(0,x[:,:,:8],x[:,:,:8]+7)
            k,v = s.range(2,8)
            self.assertEqual(k.flatten().tolist(), list(range(2,8)))
            self.assertTrue(torch.equal(v,k+7))
            s.write(8,x[:,:,8:11],x[:,:,8:11]+7)
            k,v = s.range(5,11)
            self.assertEqual(k.flatten().tolist(), list(range(5,11)))
            self.assertTrue(torch.equal(v,k+7))
            with self.assertRaises(ValueError):
                s.range(4,8)
            global_slot = Slot(x,x,6,False)
            global_slot.write(0,x[:,:,:4],x[:,:,:4])
            with self.assertRaises(ValueError):
                global_slot.write(4,x[:,:,4:8],x[:,:,4:8])
            self.assertEqual(global_slot.end,4)
            global_slot.write(4,x[:,:,4:6],x[:,:,4:6])
            self.assertEqual(global_slot.range(0,6)[0].flatten().tolist(), list(range(6)))

    def test_v2_ring_parity_storage_and_close(self):
        m = TinyV2().eval()
        tokens = torch.randint(0,37,(1,21))
        historical, fixed, ring = HistoricalRequest(m,2,40), RequestKV(m,2,40), RingRequestKV(m,2,40)
        with self.assertRaises(RuntimeError):
            ring.step(tokens)
        self.assertFalse(ring.slots)
        with torch.no_grad():
            expected = historical.step(tokens)
            h = fixed.step(tokens)
            got = ring.step(tokens)
            torch.testing.assert_close(expected,h,atol=0,rtol=0)
            torch.testing.assert_close(expected,got,atol=3e-6,rtol=3e-5)
            self.assertEqual(fixed.previous.untyped_storage().nbytes(), 16)
            self.assertEqual(ring.previous.untyped_storage().nbytes(), 16)
            self.assertGreater(historical.previous.untyped_storage().nbytes(), 16)
            self.assertLess(ring.permanent_cache_bytes,fixed.permanent_cache_bytes*0.6)
            self.assertTrue(all(not t.requires_grad and t.grad_fn is None
                 for slot in ring.slots.values() for t in (slot.k,slot.v)))
            for _ in range(18):
                token = torch.randint(0,37,(1,1))
                expected = historical.step(token)
                h = fixed.step(token)
                got = ring.step(token)
                torch.testing.assert_close(expected,h,atol=0,rtol=0)
                torch.testing.assert_close(expected,got,atol=3e-6,rtol=3e-5)
            with self.assertRaises(ValueError):
                ring.step(torch.zeros(1,2,dtype=torch.long))
            self.assertFalse(ring.closed)
            ring.step(torch.tensor([[0]]))
            with self.assertRaises(ValueError):
                ring.step(torch.tensor([[0]]))
        ring.close()
        self.assertFalse(ring.slots)
        self.assertIsNone(ring.previous)
        self.assertIsNone(ring.model)
        with torch.no_grad(), self.assertRaises(RuntimeError):
            ring.step(torch.tensor([[0]]))

    def test_request_releases_on_backend_failure_and_context_exit(self):
        m = TinyV2().eval()
        data = torch.tensor([[2,3,4]])
        with torch.no_grad():
            request = RingRequestKV(m,2,10)
            def fail(*args):
                raise RuntimeError("controlled failure after allocation")
            with patch.object(m.base.blocks[2].mlp,"forward",side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,"controlled failure"):
                    request.step(data)
            self.assertTrue(request.closed)
            self.assertEqual(request.permanent_cache_bytes,0)
            self.assertIsNone(request.model)
            with RequestKV(m,2,10) as request:
                request.step(data)
                self.assertGreater(request.permanent_cache_bytes,0)
            self.assertEqual(request.permanent_cache_bytes,0)

    def test_migration_clears_plain_projection_cache(self):
        m=TinyV2().eval()
        m._nexus_vocab=torch.ones(100,24)
        m._nexus_vocab_key=("old",)
        engine=V2Inference(m)
        engine.to(dtype=torch.float64)
        self.assertFalse(hasattr(m,"_nexus_vocab"))
        self.assertFalse(hasattr(m,"_nexus_vocab_key"))
        self.assertEqual(m.base.embed.weight.dtype,torch.float64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
