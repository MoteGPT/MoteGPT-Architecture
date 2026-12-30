"""Black-box local MCP smoke. No network, OpenCode, GPU or original weights."""
import argparse
import hashlib
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import unittest

BRIDGE=Path(__file__).with_name("bridge.py").resolve()
ROOT=BRIDGE.parent.parent
PREFIX="io.modelcontextprotocol/"
GOOD={PREFIX+"protocolVersion":"2026-07-28",PREFIX+"clientCapabilities":{}}
PIN=None
TRAIN=False
class Client:
    def __init__(self,pin=None,allow=False,allow_native=False):
        cmd=[sys.executable,"-I","-B",str(BRIDGE),"--manifest-sha",pin or PIN]
        if allow:cmd+=["--allow-micro-train"]
        if allow_native:cmd+=["--allow-native-cpu"]
        self.p=subprocess.Popen([*cmd,"serve"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.responses=queue.Queue();self.i=0
        def read():
            try:
                for line in self.p.stdout:self.responses.put(json.loads(line))
            finally:self.responses.put(None)
        self.reader=threading.Thread(target=read,daemon=True); self.reader.start()
    def raw(self,b):
        self.p.stdin.write(b);self.p.stdin.flush()
    def send(self,m):self.raw((json.dumps(m,allow_nan=False)+"\n").encode())
    def start(self,method,body=None,meta=None):
        self.i+=1
        self.send({"jsonrpc":"2.0","id":self.i,"method":method,"params":{"_meta":GOOD if meta is None else meta,**(body or {})}})
        return self.i
    def result(self,ident,timeout=10):
        r=self.responses.get(timeout=timeout)
        assert r is not None and r["jsonrpc"]=="2.0" and type(r["id"]) is type(ident) and r["id"]==ident,r
        return r
    def rpc(self,method,body=None,meta=None):return self.result(self.start(method,body,meta))
    def call(self,name,args=None,timeout=10):
        ident=self.start("tools/call",{"name":name,"arguments":args or {}})
        return self.result(ident,timeout)["result"]
    def close(self):
        if not self.p.stdin.closed:self.p.stdin.close()
        try: rc=self.p.wait(8)
        except subprocess.TimeoutExpired:
            self.p.kill();self.p.wait();raise
        err=self.p.stderr.read()
        self.reader.join(2)
        self.p.stdout.close();self.p.stderr.close()
        assert rc==0,(rc,err[:200])
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
def payload(r):
    assert not r["isError"],r
    return json.loads(r["content"][0]["text"])
class Protocol(unittest.TestCase):
    def test_discovery_catalog_no_handshake_required(self):
        with Client() as c:
            r=c.rpc("server/discover")["result"]
            self.assertEqual(["2026-07-28"],r["supportedVersions"])
            self.assertEqual("complete",r["resultType"])
            self.assertEqual((0,"private"),(r["ttlMs"],r["cacheScope"]))
            catalog=c.rpc("tools/list")["result"]
            self.assertEqual((0,"private"),(catalog["ttlMs"],catalog["cacheScope"]))
            tools=catalog["tools"]
            self.assertEqual(sorted(t["name"] for t in tools),[t["name"] for t in tools])
            self.assertEqual({"test","verify","status","plan_native","train_micro","inspect_micro","native_status","train_native_cpu","resume_native_cpu","stop_native_cpu"},{t["name"] for t in tools})
            self.assertTrue(all(not t["inputSchema"]["additionalProperties"] for t in tools))
        with Client() as c:self.assertEqual("manual_plan_only",payload(c.call("status"))["native"])
    def test_version_and_capabilities(self):
        with Client() as c:
            self.assertEqual(-32022,c.rpc("tools/list",meta={**GOOD,PREFIX+"protocolVersion":"2025-11-25"})["error"]["code"])
            self.assertEqual(-32602,c.rpc("tools/list",meta={})["error"]["code"])
            self.assertEqual(-32602,c.rpc("tools/list",meta={PREFIX+"protocolVersion":"2026-07-28"})["error"]["code"])
            self.assertEqual(-32601,c.rpc("initialize")["error"]["code"])
            self.assertEqual(-32601,c.rpc("ping")["error"]["code"])
            self.assertEqual(-32601,c.rpc("custom/raw-command")["error"]["code"])
    def test_syntax_and_nonrequests(self):
        with Client() as c:
            for raw in [b"oops\n",b'{"id":1,"id":2}\n',b"\xff\n"]:
                c.raw(raw);self.assertEqual(-32700,c.responses.get(timeout=2)["error"]["code"])
            c.send({"jsonrpc":"2.0","method":"tools/call","params":{"name":"train_micro"}})
            self.assertEqual("complete",c.rpc("server/discover")["result"]["resultType"])
    def test_frame_bound(self):
        with Client() as c:
            c.raw(b"x"*65537+b"\n")
            self.assertEqual(-32700,c.responses.get(timeout=5)["error"]["code"])
            self.assertEqual(0,c.p.wait(5))
    def test_verify_and_wrong_pin(self):
        with Client() as c:
            v=payload(c.call("verify"))
            self.assertGreater(v["files"],383)
            self.assertEqual(370,v["archived_files"]);self.assertEqual(PIN,v["manifest_sha256"])
        with Client("0"*64) as c:
            self.assertTrue(c.call("verify")["isError"])
            self.assertTrue(c.call("test")["isError"])
    def test_native_plans_never_execute(self):
        with Client() as c:
            for mode in ("head","lora","qlora"):
                for action in ("smoke","train","resume","stop"):
                    p=payload(c.call("plan_native",dict(mode=mode,action=action,device="cpu")))
                    self.assertIs(p["executed"],False)
                    if action=="stop":self.assertTrue(p["relative_path"].endswith("/STOP"))
                    else:
                        self.assertIn("nexus.train_rc",p["argv"]);self.assertIn(PIN,p["argv"])
                        self.assertEqual(action=="resume","--resume" in p["argv"])
    def test_no_freeform_arguments_or_paths(self):
        with Client() as c:
            bad=[("status",{"shell":"dir"}),("inspect_micro",{"run":"../outside"}),("train_micro",{"variant":"transformer","seed":False,"threads":1}),
                 ("train_micro",{"variant":"transformer","seed":1,"threads":5}),("train_micro",{"variant":"transformer","seed":0,"threads":1}),
                 ("plan_native",{"mode":"lora","action":"smoke; echo bad","device":"cpu"}),("verify",{"path":"/tmp"})]
            for name,args in bad:
                with self.subTest(name=name,args=args):self.assertTrue(c.call(name,args)["isError"])
            self.assertEqual(-32602,c.rpc("tools/call",{"name":"exec","arguments":{}})["error"]["code"])
            self.assertTrue(c.call("train_micro",{"variant":"transformer","seed":1,"threads":1})["isError"])
    def test_native_disabled_and_foreign(self):
        with Client() as c:
            self.assertEqual("no_owned_run",payload(c.call("native_status"))["state"])
            self.assertTrue(c.call("train_native_cpu",{"mode":"lora"})["isError"])
            self.assertTrue(c.call("resume_native_cpu",{"run":"mcp_native_0123456789abcdef"})["isError"])
            self.assertTrue(c.call("stop_native_cpu",{"run":"mcp_native_0123456789abcdef"})["isError"])
            self.assertTrue(c.call("stop_native_cpu",{"run":"../../foreign"})["isError"])
            self.assertTrue(c.call("train_native_cpu",{"mode":"head","device":"cuda"})["isError"])
    def test_native_actual_asset_absence_refusal(self):
        # Cold source-only test must never touch a real owner corpus.
        if (ROOT/"continuation_data").exists():self.skipTest("source-only native refusal test")
        with Client(allow_native=True) as c:
            started=c.call("train_native_cpu",{"mode":"head"},timeout=45)
            self.assertTrue(started["isError"])
            state=payload(c.call("native_status"))
            self.assertEqual("stopped_or_refused",state["state"])
            self.assertIn("Cannot admit pinned train",state["reason"])
            self.assertIsNone(state["step"])
            self.assertFalse((ROOT/"nexus"/"production_rc_v2"/"runs"/state["run"]).exists())
            self.assertTrue(c.call("train_native_cpu",{"mode":"head"})["isError"])
            self.assertTrue(c.call("resume_native_cpu",{"run":state["run"]})["isError"])
    def test_owned_stop_marker_and_early_cancel(self):
        import importlib.util,tempfile
        from unittest.mock import patch
        spec=importlib.util.spec_from_file_location("mote_bridge_stop_under_test",BRIDGE)
        bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();run="mcp_native_1234567890abcdef"
            with patch.object(bridge,"ROOT",root):
                s=bridge.Service(PIN,False,True)
                s.native={"run":run,"mode":"head","state":"running","requested_steps":2}
                s.native_cancel=threading.Event()
                self.assertEqual("cancellation_requested_before_run_directory",s.native_stop(run)["state"])
                self.assertTrue(s.native_cancel.is_set())
                p=root/"nexus"/"production_rc_v2"/"runs"/run;p.mkdir(parents=True)
                with self.assertRaises(bridge.Refused):s.native_stop("mcp_native_0000000000000000")
                self.assertEqual("stop_requested",s.native_stop(run)["state"])
                self.assertEqual(b"",(p/"STOP").read_bytes())
                self.assertEqual("already_requested",s.native_stop(run)["state"])
                self.assertTrue(s.native_status()["stop_requested"])

    def test_real_native_suite(self):
        with Client() as c:self.assertEqual({"suite":"nexus.test_production_data","tests":7,"passed":True},payload(c.call("test",timeout=65)))
    def test_cancel_and_shutdown(self):
        with Client() as c:
            req=c.start("tools/call",{"name":"test"})
            c.send({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":req}})
            self.assertEqual("complete",c.rpc("server/discover")["result"]["resultType"])
        with Client() as c:c.start("tools/call",{"name":"test"})
    def test_supervisor_deadline_and_output_bound(self):
        import importlib.util
        from unittest.mock import patch
        spec=importlib.util.spec_from_file_location("mote_bridge_under_test",BRIDGE)
        bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
        with self.assertRaisesRegex(bridge.Refused,"deadline"):bridge.worker(PIN,"test",[],0)
        # Tighten only the collector cap and exercise actual trusted test subprocess.
        with patch.object(bridge,"OUTPUT",4),self.assertRaisesRegex(bridge.Refused,"output exceeded"):
            bridge.worker(PIN,"test",[],10)
    def test_worker_parent_eof(self):
        cmd=[sys.executable,"-I","-B",str(BRIDGE),"--manifest-sha",PIN,"_worker","test"]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
            out,err=p.communicate(b"",timeout=8)
            self.assertEqual(79,p.returncode,(out,err));self.assertEqual(b"",out)
    def test_actual_micro_if_requested(self):
        if not TRAIN:self.skipTest("add --with-micro for one real 96-step CPU run")
        args={"variant":"mote-hybrid","seed":31,"threads":1}
        with Client(allow=True) as c:
            trained=payload(c.call("train_micro",args,timeout=130));run=trained["run"]
            r=payload(c.call("inspect_micro",{"run":run},timeout=35))
            data=r["receipt"];self.assertEqual(data,trained["receipt"]);self.assertEqual(49152,data["processed_input_tokens"])
            self.assertEqual(768,data["supervised_tokens"]);self.assertLessEqual(data["params"],1_000_000)
            self.assertEqual("mote-hybrid",data["variant"])
            self.assertEqual(data["weights_sha256"],hashlib.sha256((ROOT/"micro_runs"/run/"weights.npz").read_bytes()).hexdigest())
            self.assertTrue(c.call("train_micro",args)["isError"])
            print("Micro receipt:",run,data["params"],data["actual_steps"],data["weights_sha256"])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest-sha",required=True);p.add_argument("--with-micro",action="store_true")
    opts=p.parse_args();PIN=opts.manifest_sha;TRAIN=opts.with_micro
    unittest.main(argv=[sys.argv[0]],verbosity=2)
