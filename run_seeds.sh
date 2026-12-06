#!/usr/bin/env bash
for s in 1 2 3; do
  python src/run_one.py --name crop176_128_seed$s --size 128 --crop 176 --seed $s
  python src/run_one.py --name crop176_176_seed$s --size 176 --crop 176 --seed $s
done