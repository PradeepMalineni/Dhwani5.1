#!/usr/bin/env python3
"""Generate gRPC code from protocol buffer definitions."""

import subprocess
import sys
from pathlib import Path

def main():
    project_root = Path(__file__).parent.parent
    proto_dir = project_root / "proto"
    output_dir = project_root / "src" / "services"
    
    proto_file = proto_dir / "realtime_sign_to_speech.proto"
    
    if not proto_file.exists():
        print(f"❌ Proto file not found: {proto_file}")
        return 1
    
    print(f"🔧 Generating gRPC code from {proto_file}...")
    
    cmd = [
        sys.executable, "-m", "grpc_tools.protoc",
        f"-I{proto_dir}",
        f"--python_out={output_dir}",
        f"--grpc_python_out={output_dir}",
        str(proto_file)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ Generated protobuf code in {output_dir}")
        print(f"   Files created:")
        print(f"   - {output_dir}/realtime_sign_to_speech_pb2.py")
        print(f"   - {output_dir}/realtime_sign_to_speech_pb2_grpc.py")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Error generating protobuf code: {e}")
        return 1
    except FileNotFoundError:
        print("❌ grpc_tools.protoc not found. Install with:")
        print("   pip install grpcio-tools")
        return 1

if __name__ == "__main__":
    sys.exit(main())

