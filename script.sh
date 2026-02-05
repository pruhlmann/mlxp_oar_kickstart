#!/bin/bash
#OAR -l core=1,walltime=1:00:00
#OAR -t besteffort
#OAR -t idempotent

source .venv/bin/activate

python main.py \
    estimator=npe,nle \
    model=maf,nsf \
    num_simulations=100,1000,10000 \
    seed=1,2,3
