"""Shard meetings across CPU workers while the acoustic GPU job is running."""
import sys
import v9.pc as pc
index,count=map(int,sys.argv[1:3])
original=pc.rows
pc.rows=lambda job:original(job)[index::count]
sys.argv=[sys.argv[0],'cpu',*sys.argv[3:]]
pc.main()
