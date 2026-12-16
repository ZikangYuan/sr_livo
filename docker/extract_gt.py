#!/usr/bin/env python3
"""Writes the NTU-VIRAL Leica prism positions (/leica/pose/relative) of a bag to "t x y z" lines."""
import sys

import rosbag


def main():
    n = 0
    with open(sys.argv[2], 'w') as f, rosbag.Bag(sys.argv[1]) as bag:
        for _, m, _ in bag.read_messages(topics=['/leica/pose/relative']):
            p = m.pose.position if hasattr(m, 'pose') else m.point
            f.write(f"{m.header.stamp.to_sec():.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f}\n")
            n += 1
    print(f"[demo] ground truth poses: {n}")


if __name__ == '__main__':
    main()
