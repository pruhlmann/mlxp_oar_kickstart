#!/bin/bash
#OAR -l core=1,walltime=1:00:00
#OAR -t besteffort
#OAR -t idempotent

source .venv/bin/activate

python main.py \
    optimizer.lr=5e-4,1e-3,1e-2 \
    model.hidden_features=50,100 \
    num_simulations=500,1000,5000 \
    seed=1,2,3
