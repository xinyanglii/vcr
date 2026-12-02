#!/bin/bash

# one MATLAB process per base station (18 BSs); bsindices selects the BS in e2esim.m
for i in {1..18}; do
  nohup matlab -nodesktop -nodisplay -nosplash \
    -r "bsindices=$i; run('e2esim.m'); exit" \
    > "output_$i.log" 2>&1 &
done

wait
