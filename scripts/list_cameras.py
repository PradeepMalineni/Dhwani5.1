#!/usr/bin/env python3
"""List available cameras and test access."""

import cv2
import sys

def main():
    print("🔍 Checking available cameras...\n")
    
    available_cameras = []
    
    for i in range(5):  # Check first 5 camera indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                print(f"✅ Camera {i}: Available")
                print(f"   Resolution: {width}x{height}")
                print(f"   FPS: {fps:.1f}")
                print()
                
                available_cameras.append(i)
            else:
                print(f"⚠️  Camera {i}: Opens but cannot read frames")
                print()
            cap.release()
        else:
            print(f"❌ Camera {i}: Not available")
            print()
    
    if available_cameras:
        print(f"\n✅ Found {len(available_cameras)} working camera(s): {available_cameras}")
        print(f"\n💡 Use --camera {available_cameras[0]} in your gRPC client")
    else:
        print("\n❌ No cameras found!")
        print("\nTroubleshooting:")
        print("1. Check camera permissions:")
        print("   System Settings → Privacy & Security → Camera")
        print("   Make sure Terminal/Python has camera access")
        print("\n2. Check if camera is in use by another app")
        print("\n3. Try restarting your terminal/IDE")
    
    return 0 if available_cameras else 1

if __name__ == "__main__":
    sys.exit(main())

