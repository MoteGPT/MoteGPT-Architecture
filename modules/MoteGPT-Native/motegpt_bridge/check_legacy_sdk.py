"""End-to-end independent installed MCP Python SDK 1.29.0, legacy stdio."""
import argparse,asyncio,importlib.metadata,json,sys
from pathlib import Path
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

async def main(pin):
    path=Path(__file__).with_name("bridge.py").resolve()
    server=StdioServerParameters(command=sys.executable,args=["-I","-B",str(path),"--manifest-sha",pin,"--legacy-stdio","serve"])
    async with stdio_client(server) as (read,write):
        async with ClientSession(read,write) as session:
            init=await session.initialize()
            assert init.protocolVersion=="2025-11-25"
            tools=await session.list_tools()
            names={t.name for t in tools.tools}
            assert names=={"verify","status","plan_native","test","train_micro","inspect_micro","native_status","train_native_cpu","resume_native_cpu","stop_native_cpu"}
            for name,args in [("verify",{}),("status",{}),("test",{}),("native_status",{})]:
                r=await session.call_tool(name,args)
                assert not r.isError,(name,r)
                data=json.loads(r.content[0].text)
                if name=="verify":assert data["manifest_sha256"]==pin
                if name=="test":assert data["passed"]
                if name=="native_status":assert data["state"]=="no_owned_run"
            refused=await session.call_tool("train_native_cpu",{"mode":"lora"})
            assert refused.isError
            refused=await session.call_tool("stop_native_cpu",{"run":"mcp_native_0123456789abcdef"})
            assert refused.isError
            print(json.dumps({"state":"SDK_LEGACY_STDIO_PASS","sdk":importlib.metadata.version("mcp"),
              "protocol":init.protocolVersion,"tools":len(names),"accepted_calls":4,"refused_calls":2},sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    asyncio.run(main(a.manifest_sha))
