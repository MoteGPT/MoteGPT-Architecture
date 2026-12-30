"""One fixed command facade for MoteGPT Unified."""
import argparse,runpy,sys
COMMANDS={"verify":"nexus.production_source","assets":"nexus.production_assets",
          "train":"nexus.train_rc","chat":"nexus.rc_chat","eval":"nexus.rc_eval",
          "corpus":"nexus.reviewed_corpus","micro":"motegpt_micro.cli","mcp":"motegpt_bridge.bridge"}
def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("command",choices=COMMANDS)
    if len(sys.argv)<2 or sys.argv[1] in ("--help","-h"):
        parser.print_help();return
    first=parser.parse_args(sys.argv[1:2])
    sys.argv=[sys.argv[0],*sys.argv[2:]]
    runpy.run_module(COMMANDS[first.command],run_name="__main__")
if __name__=="__main__":main()
